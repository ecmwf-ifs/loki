# SPDX-FileCopyrightText: 2018 European Centre for Medium-Range Weather Forecasts (ECMWF)
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileComment: In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from more_itertools import split_at

from loki.analyse import dataflow_analysis_attached
from loki.batch import Transformation
from loki.ir import (
    nodes as ir, FindNodes, FindScopes, FindVariables, Transformer,
    NestedTransformer, is_loki_pragma, pragmas_attached,
)
from loki.tools import as_tuple, flatten
from loki.types import BasicType
from loki.expression import symbols as sym

from loki.transformations.utilities import (
    find_driver_loops, check_routine_sequential
)


__all__ = [
    'RemoveLoopTransformer', 'SCCDevectorTransformation', 'extract_sections',
]


_SEPARATOR_NODE_TYPES = (ir.Loop, ir.Conditional, ir.MultiConditional)


def is_unstructured_data_pragma(pragma):
    """
    Check if :data:`pragma` is a ``!$loki unstructured-data`` or
    ``!$loki exit unstructured-data`` directive.

    Such directives are not allowed inside compute regions, and therefore
    separate vector and block sections.
    """
    return (
        is_loki_pragma(pragma, starts_with='unstructured-data') or
        is_loki_pragma(pragma, starts_with='exit unstructured-data')
    )


def _add_separator(node, section, separator_nodes):
    """
    Add either the current node or its outermost parent node from the list of types
    defining a region separator (:data:`_SEPARATOR_NODE_TYPES`) to the list of
    separator nodes.
    """

    if node in section:
        # If the node is at the current section's level, it's a separator
        separator_nodes.append(node)

    else:
        # If the node is deeper in the IR tree, it's highest ancestor is used
        ancestors = flatten(FindScopes(node).visit(section))
        ancestor_scopes = [a for a in ancestors if isinstance(a, _SEPARATOR_NODE_TYPES)]
        if len(ancestor_scopes) > 0 and ancestor_scopes[0] not in separator_nodes:
            separator_nodes.append(ancestor_scopes[0])

    return separator_nodes


def extract_sections(section, find_separators, keep_section):
    """
    Extract contiguous sections of nodes that are not interrupted by
    separator nodes.

    Separator nodes are determined anywhere in the IR tree of :data:`section`.
    If a separator node is nested inside a :any:`Loop`, :any:`Conditional`
    or :any:`MultiConditional`, the outermost of these ancestors in
    :data:`section` becomes the separator instead. The bodies of separator
    nodes are processed recursively to find nested sections.

    Parameters
    ----------
    section : tuple of :any:`Node`
        A section of nodes from which to extract sub-sections.
    find_separators : callable
        Callable that receives a section and returns the separator nodes
        within its IR tree.
    keep_section : callable
        Callable that receives an extracted sub-section and returns `True`
        if it should be kept.

    Returns
    -------
    list of tuple of :any:`Node`
        The extracted sections.
    """
    separator_nodes = []
    for node in find_separators(section):
        separator_nodes = _add_separator(node, section, separator_nodes)

    # Extract contiguous node sections between separator nodes
    assert all(n in section for n in separator_nodes)
    subsections = [as_tuple(s) for s in split_at(section, lambda n: n in separator_nodes)]
    subsections = [s for s in subsections if keep_section(s)]

    # Recurse on all separator nodes that might contain further sections
    for separator in separator_nodes:

        if isinstance(separator, ir.Loop):
            subsections += extract_sections(separator.body, find_separators, keep_section)

        if isinstance(separator, ir.Conditional):
            subsections += extract_sections(separator.body, find_separators, keep_section)
            # we need to prevent that all (possibly nested) 'else_bodies' are completely wrapped as a section,
            # as 'Conditional's rely on the fact that the first element of each 'else_body'
            # (if 'has_elseif') is a Conditional itself
            for ebody in separator.else_bodies:
                subsections += extract_sections(ebody, find_separators, keep_section)

        if isinstance(separator, (ir.MultiConditional, ir.TypeConditional)):
            for body in separator.bodies:
                subsections += extract_sections(body, find_separators, keep_section)
            subsections += extract_sections(separator.else_body, find_separators, keep_section)

    return subsections


class RemoveLoopTransformer(Transformer):
    """
    A :any:`Transformer` that removes all loops over the specified
    dimension.

    Parameters
    ----------
    dimension : :any:`Dimension`
        The dimension specifying the horizontal vector dimension
    """
    # pylint: disable=unused-argument

    def __init__(self, dimension, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dimension = dimension

    def visit_tuple(self, o, **kwargs):
        """
        Visit all elements in a tuple, splicing bodies of removed loops flat so
        both rebuilding and ``inplace=True`` updates avoid nested tuples.
        """
        updated = []
        for i in o:
            visited = self.visit(i, **kwargs)
            if isinstance(i, ir.Loop) and i.variable == self.dimension.index:
                updated.extend(visited)
            elif visited is not None and as_tuple(visited):
                updated.append(visited)
        return tuple(updated)

    visit_list = visit_tuple

    def visit_Loop(self, loop, **kwargs):
        if loop.variable == self.dimension.index:
            # Recurse and return body as replacement
            return self.visit(loop.body, **kwargs)

        # Rebuild loop after recursing to children
        return self._rebuild(loop, self.visit(loop.children, **kwargs))


class SCCDevectorTransformation(Transformation):
    """
    A set of utilities that can be used to strip vector loops from a :any:`Subroutine`
    and determine the regions of the IR to be placed within thread-parallel loop directives.

    Parameters
    ----------
    horizontal : :any:`Dimension`
        :any:`Dimension` object describing the variable conventions used in code
        to define the horizontal data dimension and iteration space.
    trim_vector_sections : bool
        Flag to trigger trimming of extracted vector sections to remove
        nodes that are not assignments involving vector parallel arrays.
    """

    def __init__(self, horizontal, trim_vector_sections=False):
        self.horizontal = horizontal
        self.trim_vector_sections = trim_vector_sections

    @staticmethod
    def find_vector_separators(section, horizontal):
        """
        Find nodes in the IR tree of :data:`section` that separate vector-level
        computations, such as calls to non-sequential routines, reduction and
        separator pragmas, or vector-level pointer assignments and intrinsics.

        Parameters
        ----------
        section : tuple of :any:`Node`
            A section of nodes in which to find separator nodes
        horizontal: :any:`Dimension`
            The dimension specifying the horizontal vector dimension
        """
        separators = []

        for call in FindNodes(ir.CallStatement).visit(section):

            # check if calls have been enriched
            if call.routine is not BasicType.DEFERRED:
                # check if called routine is marked as sequential
                if check_routine_sequential(routine=call.routine):
                    continue

            separators.append(call)

        for pragma in FindNodes(ir.Pragma).visit(section):
            # Reductions over thread-parallel regions should be marked as a separator node,
            # as well as unstructured data directives, which are not allowed in compute regions
            if (is_loki_pragma(pragma, starts_with='vector-reduction') or
                is_loki_pragma(pragma, starts_with='end vector-reduction') or
                is_loki_pragma(pragma, starts_with='separator') or
                is_unstructured_data_pragma(pragma)):

                separators.append(pragma)

        for assign in FindNodes(ir.Assignment).visit(section):
            if assign.ptr and isinstance(assign.rhs, sym.Array):
                if any(s in assign.rhs.shape for s in horizontal.size_expressions):
                    separators.append(assign)

            if isinstance(assign.rhs, sym.InlineCall):
                # filter out array arguments
                # we can't use arg_map here because intrinsic functions are not enriched
                _params = assign.rhs.parameters + as_tuple(assign.rhs.kw_parameters.values())
                _params = [p for p in _params if isinstance(p, sym.Array)]

                # check if a horizontal array is passed as an argument, meaning we have a vector
                # InlineCall, e.g. an array reduction intrinsic
                for p in _params:
                    if any(s in (p.dimensions or p.shape) for s in horizontal.size_expressions):
                        separators.append(assign)

        return separators

    @classmethod
    def extract_vector_sections(cls, section, horizontal):
        """
        Extract a contiguous sections of nodes that contains vector-level
        computations and are not interrupted by recursive subroutine calls
        or nested control-flow structures.

        Parameters
        ----------
        section : tuple of :any:`Node`
            A section of nodes from which to extract vector-level sub-sections
        horizontal: :any:`Dimension`
            The dimension specifying the horizontal vector dimension
        """
        return extract_sections(
            section,
            find_separators=lambda s: cls.find_vector_separators(s, horizontal),
            # Filter sub-sections that do not use the horizontal loop index variable
            keep_section=lambda s: horizontal.index in list(FindVariables().visit(s))
        )

    @classmethod
    def get_trimmed_sections(cls, routine, horizontal, sections):
        """
        Trim extracted vector sections to remove nodes that are not assignments
        involving vector parallel arrays.
        """

        trimmed_sections = ()
        with dataflow_analysis_attached(routine):
            for sec in sections:
                vec_nodes = [node for node in sec if horizontal.index.lower() in node.uses_symbols]
                start = sec.index(vec_nodes[0])
                end = sec.index(vec_nodes[-1])

                trimmed_sections += (sec[start:end+1],)

        return trimmed_sections

    def transform_subroutine(self, routine, **kwargs):
        """
        Apply SCCDevector utilities to a :any:`Subroutine`.

        Parameters
        ----------
        routine : :any:`Subroutine`
            Subroutine to apply this transformation to.
        role : string
            Role of the subroutine in the call tree; should be ``"kernel"``
        """
        role = kwargs['role']
        targets = kwargs.get('targets', ())

        if role == 'kernel':
            self.process_kernel(routine)
        if role == "driver":
            self.process_driver(routine, targets=targets)

    def process_kernel(self, routine):
        """
        Applies the SCCDevector utilities to a "kernel". This consists simply
        of stripping vector loops and determing which sections of the IR can be
        placed within thread-parallel loops.

        Parameters
        ----------
        routine : :any:`Subroutine`
            Subroutine to apply this transformation to.
        """

        # Remove vector loops together with their OpenMP directives, not Loki markers.
        with pragmas_attached(routine, ir.Loop, keyword='omp'):
            routine.body = RemoveLoopTransformer(dimension=self.horizontal).visit(routine.body)

        # Extract vector-level compute sections from the kernel
        with pragmas_attached(routine, ir.CallStatement):
            sections = self.extract_vector_sections(routine.body.body, self.horizontal)

        if self.trim_vector_sections:
            sections = self.get_trimmed_sections(routine, self.horizontal, sections)

        # Replace sections with marked Section node
        section_mapper = {s: ir.Section(body=s, label='vector_section') for s in sections}
        routine.body = NestedTransformer(section_mapper).visit(routine.body)

    def process_driver(self, routine, targets=()):
        """
        Applies the SCCDevector utilities to a "driver". This consists simply
        of stripping vector loops and determining which sections of the IR can be
        placed within thread-parallel loops.

        Parameters
        ----------
        routine : :any:`Subroutine`
            Subroutine to apply this transformation to.
        targets : list or string
            List of subroutines that are to be considered as part of
            the transformation call tree.
        """

        with pragmas_attached(routine, ir.Loop):
            driver_loops = find_driver_loops(section=routine.body, targets=targets)

        driver_loop_map = {}
        for loop in driver_loops:
            with pragmas_attached(loop, ir.Loop, keyword='omp'):
                body = RemoveLoopTransformer(dimension=self.horizontal, inplace=True).visit(loop.body)
                loop._update(body=body)
            with pragmas_attached(routine, ir.CallStatement):
                sections = self.extract_vector_sections(loop.body, self.horizontal)
            if self.trim_vector_sections:
                sections = self.get_trimmed_sections(loop, self.horizontal, sections)
            section_mapper = {s: ir.Section(body=s, label='vector_section') for s in sections}
            driver_loop_map[loop] = NestedTransformer(section_mapper).visit(loop)
        routine.body = Transformer(driver_loop_map).visit(routine.body)
