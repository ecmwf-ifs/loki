# SPDX-FileCopyrightText: 2018 European Centre for Medium-Range Weather Forecasts (ECMWF)
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileComment: In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import inspect

from loki.batch import Transformation, ProcedureItem, ModuleItem
from loki.ir import (
    FindNodes, Pragma, Transformer, get_pragma_command_and_parameters
)

__all__ = ['PragmaModelTransformation']


def _join_param(val):
    if isinstance(val, list):
        return ', '.join(v.strip() for v in val if v)
    return val


def _format_acc_data_clauses(parameters):
    content = ''
    if params_in := _join_param(parameters.get('in')):
        content += f' copyin({params_in})'
    if params_inout := _join_param(parameters.get('inout')):
        content += f' copy({params_inout})'
    if params_out := _join_param(parameters.get('out')):
        content += f' copyout({params_out})'
    if params_create := _join_param(parameters.get('create')):
        content += f' create({params_create})'
    if params_default := _join_param(parameters.get('default')):
        content += f' default({params_default})'
    if params_present := _join_param(parameters.get('present')):
        content += f' present({params_present})'
    if params_asynchronous := _join_param(parameters.get('async')):
        content += f' async({params_asynchronous})'
    return content


def _format_omp_data_clauses(parameters):
    content = ''
    params_in = _join_param(parameters.get('in'))
    params_present = _join_param(parameters.get('present'))
    # both 'in'/'copyin' and 'present' map to 'map(to: ...)'
    if params_in and params_present:
        content += f' map(to: {params_in}, {params_present})'
    elif params_in:
        content += f' map(to: {params_in})'
    elif params_present:
        content += f' map(to: {params_present})'
    if params_inout := _join_param(parameters.get('inout')):
        content += f' map(tofrom: {params_inout})'
    if params_out := _join_param(parameters.get('out')):
        content += f' map(from: {params_out})'
    if params_create := _join_param(parameters.get('create')):
        content += f' map(alloc: {params_create})'
    return content


class GenericPragmaMapper:
    """
    A generic pragma mapper class.

    Pragmas in the form

    ``!$loki command-optionally-with-hyphen [param] [param_with_val(val)]``

    get a visitor/handler method that looks like

    .. code-block::
       def visit_command_optionally_with_hyphen(self, pragma, [**kwargs]):
           pass

    The handler is responsible for returning either None or the updated
    pragma.
    """
    # pylint: disable=unused-argument
    def __init__(self):
        handlers = {}
        prefix = "pmap_"
        for (name, meth) in inspect.getmembers(self, predicate=inspect.ismethod):
            if not name.startswith(prefix):
                continue
            argspec = inspect.getfullargspec(meth)
            if len(argspec.args) < 2:
                raise RuntimeError("Visit method signature must be "
                                   "pmap_foo(self, pragma, [**kwargs])")
            handlers[name[len(prefix):]] = meth
        self._handlers = handlers

    def lookup_method(self, starts_with):
        try:
            return self._handlers[starts_with.lower()]
        except KeyError:
            return None

    @classmethod
    def default_retval(cls):
        """
        Default return value for handler methods.

        Returns
        -------
        None
        """
        return None

    def pmap(self, pragma, **kwargs):
        starts_with, parameters = get_pragma_command_and_parameters(pragma)
        meth = self.lookup_method(starts_with.lower().replace('-', '_'))
        if meth is not None:
            return meth(pragma, parameters, **kwargs)
        return self.default_retval()


class OpenACCPragmaMapper(GenericPragmaMapper):
    """
    Loki generic pragmas to OpenACC mapper.
    """
    # pylint: disable=unused-argument
    def pmap_create(self, pragma, parameters, **kwargs):
        if param_device := parameters.get('device'):
            return Pragma(keyword='acc', content=f'declare create({param_device})')
        return self.default_retval()

    def pmap_update(self, pragma, parameters, **kwargs):
        content = ''
        if param_device := parameters.get('device'):
            content += f' device({param_device})'
        if param_host := parameters.get('host'):
            content += f' self({param_host})'
        if content:
            return Pragma(keyword='acc', content=f'update{content}')
        return self.default_retval()

    def pmap_unstructured_data(self, pragma, parameters, **kwargs):
        content = ''
        if param_in := parameters.get('in'):
            content += f' copyin({param_in})'
        if param_create := parameters.get('create'):
            content += f' create({param_create})'
        if param_attach := parameters.get('attach'):
            content += f' attach({param_attach})'
        if content:
            return Pragma(keyword='acc', content=f'enter data{content}')
        return self.default_retval()

    def pmap_exit_unstructured_data(self, pragma, parameters, **kwargs):
        content = ''
        if params_out := parameters.get('out'):
            content += f' copyout({params_out})'
        if params_delete := parameters.get('delete'):
            content += f' delete({params_delete})'
        if param_detach := parameters.get('detach'):
            content += f' detach({param_detach})'
        if content:
            # Rather than simply decrementing the dynamic reference counter,
            # finalize forces it to zero. This isn't needed for OpenMP, where
            # target exit data map(delete:<>) statement already sets the
            # dynamic reference counter to 0
            final = ' finalize' if 'finalize' in parameters else ''
            return Pragma(keyword='acc', content=f'exit data{content}{final}')
        return self.default_retval()

    def pmap_structured_data(self, pragma, parameters, **kwargs):
        content = _format_acc_data_clauses(parameters)
        if content:
            return Pragma(keyword='acc', content=f'data{content}')
        return self.default_retval()

    def pmap_end_structured_data(self, pragma, parameters, **kwargs):
        return Pragma(keyword='acc', content='end data')

    def pmap_host_data(self, pragma, parameters, **kwargs):
        if param_use_device := _join_param(parameters.get('use-device') or parameters.get('use_device')):
            return Pragma(keyword='acc', content=f'host_data use_device({param_use_device})')
        return self.default_retval()

    def pmap_end_host_data(self, pragma, parameters, **kwargs):
        return Pragma(keyword='acc', content='end host_data')

    def pmap_serial(self, pragma, parameters, **kwargs):
        content = _format_acc_data_clauses(parameters)
        return Pragma(keyword='acc', content=f'serial{content}')

    def pmap_end_serial(self, pragma, parameters, **kwargs):
        return Pragma(keyword='acc', content='end serial')

    def pmap_routine(self, pragma, parameters, **kwargs):
        if 'seq' in parameters:
            return Pragma(keyword='acc', content='routine seq')
        if 'vector' in parameters:
            return Pragma(keyword='acc', content='routine vector')
        return self.default_retval()

    def pmap_loop(self, pragma, parameters, **kwargs):
        if 'seq' in parameters:
            return Pragma(keyword='acc', content='loop seq')
        collapse_param = parameters.get('collapse')
        collapse = f' collapse({collapse_param})' if collapse_param else ''
        private_param = _join_param(parameters.get('private'))
        private = f' private({private_param})' if private_param else ''
        fprivate_param = _join_param(parameters.get('firstprivate'))
        fprivate = f' firstprivate({fprivate_param})' if fprivate_param else ''
        reduction_param = _join_param(parameters.get('reduction'))
        reduction = f' reduction({reduction_param})' if reduction_param else ''
        vlength_param = parameters.get('vlength')
        vlength = f' vector_length({vlength_param})' if vlength_param else ''
        data_clauses = _format_acc_data_clauses(parameters)

        if 'gang' in parameters and 'vector' in parameters:
            content = f'parallel loop gang vector{collapse}{private}{fprivate}{reduction}{vlength}{data_clauses}'
            return Pragma(keyword='acc', content=content)
        if 'parallel' in parameters:
            content = f'parallel loop{collapse}{private}{fprivate}{reduction}{vlength}{data_clauses}'
            return Pragma(keyword='acc', content=content)
        if 'vector' in parameters:
            content = f'loop vector{collapse}{private}{fprivate}{reduction}'
            return Pragma(keyword='acc', content=content)
        if 'gang' in parameters:
            content = f'parallel loop gang{collapse}{private}{fprivate}{reduction}{vlength}{data_clauses}'
            return Pragma(keyword='acc', content=content)
        return self.default_retval()

    def pmap_end_loop(self, pragma, parameters, **kwargs):
        if 'gang' in parameters or 'parallel' in parameters:
            return Pragma(keyword='acc', content='end parallel loop')
        return self.default_retval()

    def pmap_device_present(self, pragma, parameters, **kwargs):
        asynchronous_param = parameters.get('async')
        asynchronous = f' async({asynchronous_param})' if asynchronous_param else ''
        if param_vars := parameters.get('vars'):
            return Pragma(keyword='acc', content=f'data present({param_vars})'+asynchronous)
        return self.default_retval()

    def pmap_end_device_present(self, pragma, parameters, **kwargs):
        return Pragma(keyword='acc', content='end data')

    def pmap_device_ptr(self, pragma, parameters, **kwargs):
        asynchronous_param = parameters.get('async')
        asynchronous = f' async({asynchronous_param})' if asynchronous_param else ''
        if param_vars := parameters.get('vars'):
            return Pragma(keyword='acc', content=f'data deviceptr({param_vars})'+asynchronous)
        return self.default_retval()

    def pmap_end_device_ptr(self, pragma, parameters, **kwargs):
        return Pragma(keyword='acc', content='end data')


class OpenMPOffloadPragmaMapper(GenericPragmaMapper):
    """
    Loki generic pragmas to OpenMP offload/GPU mapper.

    TODO: this is not yet complete!

    Parameters
    ----------
    emit_thread_limit : bool, optional
        Translate generic ``vlength`` clauses to ``thread_limit`` clauses,
        by default True.
    """
    # pylint: disable=unused-argument
    def __init__(self, emit_thread_limit=True):
        """Initialise the mapper and configure thread-limit emission."""
        super().__init__()
        self.emit_thread_limit = emit_thread_limit

    def pmap_create(self, pragma, parameters, **kwargs):
        if param_device := parameters.get('device'):
            return Pragma(keyword='omp', content=f'declare target({param_device})')
        return self.default_retval()

    def pmap_update(self, pragma, parameters, **kwargs):
        content = ''
        if param_device := parameters.get('device'):
            content += f' to({param_device})'
        if param_host := parameters.get('host'):
            content += f' from({param_host})'
        if content:
            return Pragma(keyword='omp', content=f'target update{content}')
        return self.default_retval()

    def pmap_unstructured_data(self, pragma, parameters, **kwargs):
        content = ''
        if param_in := parameters.get('in'):
            content += f' map(to: {param_in})'
        if param_create := parameters.get('create'):
            content += f' map(alloc: {param_create})'
        if content:
            return Pragma(keyword='omp', content=f'target enter data{content}')
        return self.default_retval()

    def pmap_exit_unstructured_data(self, pragma, parameters, **kwargs):
        content = ''
        if params_out := parameters.get('out'):
            content += f' map(from: {params_out})'
        if params_delete := parameters.get('delete'):
            content += f' map(delete: {params_delete})'
        if content:
            return Pragma(keyword='omp', content=f'target exit data{content}')
        return self.default_retval()

    def pmap_structured_data(self, pragma, parameters, **kwargs):
        content = _format_omp_data_clauses(parameters)
        if content:
            return Pragma(keyword='omp', content=f'target data{content}')
        return self.default_retval()

    def pmap_end_structured_data(self, pragma, parameters, **kwargs):
        return Pragma(keyword='omp', content='end target data')

    def pmap_host_data(self, pragma, parameters, **kwargs):
        if param_use_device := _join_param(parameters.get('use-device') or parameters.get('use_device')):
            return Pragma(keyword='omp', content=f'target data use_device_addr({param_use_device})')
        return self.default_retval()

    def pmap_end_host_data(self, pragma, parameters, **kwargs):
        return Pragma(keyword='omp', content='end target data')

    def pmap_serial(self, pragma, parameters, **kwargs):
        content = _format_omp_data_clauses(parameters)
        return Pragma(keyword='omp', content=f'target{content}')

    def pmap_end_serial(self, pragma, parameters, **kwargs):
        return Pragma(keyword='omp', content='end target')

    def pmap_routine(self, pragma, parameters, **kwargs):
        if 'seq' in parameters:
            return Pragma(keyword='omp', content='declare target')
        return self.default_retval()

    def pmap_loop(self, pragma, parameters, **kwargs):
        if ('gang' in parameters and 'vector' in parameters) or 'parallel' in parameters:
            collapse_param = parameters.get('collapse')
            collapse = f' collapse({collapse_param})' if collapse_param else ''
            private_param = _join_param(parameters.get('private'))
            private = f' private({private_param})' if private_param else ''
            fprivate_param = _join_param(parameters.get('firstprivate'))
            fprivate = f' firstprivate({fprivate_param})' if fprivate_param else ''
            reduction_param = _join_param(parameters.get('reduction'))
            reduction = f' reduction({reduction_param})' if reduction_param else ''
            vlength_param = parameters.get('vlength')
            vlength = f' thread_limit({vlength_param})' if vlength_param and self.emit_thread_limit else ''
            data_clauses = _format_omp_data_clauses(parameters)
            content = f'target teams distribute parallel do{collapse}{private}{fprivate}{reduction}{vlength}{data_clauses}'
            return Pragma(keyword='omp', content=content)
        if 'vector' in parameters:
            # TODO: private and reduction clause?
            content = 'parallel do'
            return Pragma(keyword='omp', content=content)
        if 'gang' in parameters:
            # TODO: private clause?
            vlength_param = parameters.get('vlength')
            vlength = f' thread_limit({vlength_param})' if vlength_param and self.emit_thread_limit else ''
            content = f'target teams distribute{vlength}'
            return Pragma(keyword='omp', content=content)
        return self.default_retval()

    def pmap_end_loop(self, pragma, parameters, **kwargs):
        if ('gang' in parameters and 'vector' in parameters) or 'parallel' in parameters:
            return Pragma(keyword='omp', content='end target teams distribute parallel do')
        if 'vector' in parameters:
            return Pragma(keyword='omp', content='end parallel do')
        if 'gang' in parameters:
            return Pragma(keyword='omp', content='end target teams distribute')
        return self.default_retval()

    def pmap_omp_update_global_vars(self, pragma, parameters, **kwargs):
        # this shouldn't be necessary but is currently necessary because of a bug in OpenMP
        if params_in := parameters.get('in'):
            return Pragma(keyword='omp', content=f'target enter data map(to: {params_in})')
        return self.default_retval()



class OpenMPThreadingPragmaMapper(GenericPragmaMapper):
    """
    Loki generic pragmas to OpenMP CPU mapper.

    TODO: this is obviously incomplete!
    """
    # pylint: disable=unused-argument
    def pmap_loop(self, pragma, parameters, **kwargs):
        if 'gang' in parameters and 'vector' in parameters:
            raise NotImplementedError('Combined gang/vector loops are not supported by the OpenMP CPU mapper')
        if 'gang' in parameters:
            private_param = parameters.get('private')
            private = f' private({private_param})' if private_param else ''
            fprivate_param = parameters.get('firstprivate')
            fprivate = f' firstprivate({fprivate_param})' if fprivate_param else ''
            default_param = parameters.get('default')
            default = f' default({default_param})' if default_param else ''
            content = f'parallel do {default}{private}{fprivate}'
            return Pragma(keyword='omp', content=content)
        return self.default_retval()


class PragmaModelTransformation(Transformation):
    """
    Transformation to map Loki generic pragmas to a specific
    pragma model using a child class of :any:`GenericPragmaMapper`.

    For the mapping between Loki directives and programming model-specific annotations,
    see :ref:`programming_models:Loki directives`.

    Parameters
    ----------
    directive : False, str
        The directive(s) to be used, used to determine which
        child class of :any:`GenericPragmaMapper` is used.  Use
        ``False`` to suppress the directive translation entirely.
    keep_loki_pragmas: bool
        Keep or remove generic Loki pragmas that are not
        mapped.
    emit_thread_limit : bool, optional
        Emit ``thread_limit`` clauses from generic ``vlength`` metadata for
        ``'omp-gpu'``, by default True. Applies to ordinary and combined
        gang/vector loops. Other programming models are unaffected.
    """
    item_filter = (ProcedureItem, ModuleItem)

    def __init__(self, directive=False, keep_loki_pragmas=True, emit_thread_limit=True):
        assert directive in [False, 'openacc', 'omp-gpu', 'openmp']
        self.directive = directive
        self.keep_loki_pragmas = keep_loki_pragmas
        self.emit_thread_limit = emit_thread_limit
        pmapper_cls_map = {
            'openacc': OpenACCPragmaMapper,
            'omp-gpu': OpenMPOffloadPragmaMapper,
            'openmp': OpenMPThreadingPragmaMapper,
        }
        pmapper_cls = pmapper_cls_map.get(self.directive, None if self.keep_loki_pragmas else GenericPragmaMapper)
        pmapper_kwargs = {'emit_thread_limit': self.emit_thread_limit} if self.directive == 'omp-gpu' else {}
        self.pmapper = pmapper_cls(**pmapper_kwargs) if pmapper_cls else None

    def _create_pragma_map(self, pragmas):
        pragma_map = {}
        for pragma in pragmas:
            new_pragma = self.pmapper.pmap(pragma)
            # either keep loki pragmas that do not have a mapping
            if self.keep_loki_pragmas:
                if new_pragma is not None:
                    pragma_map[pragma] = new_pragma
            # or remove, since pmap returns None
            else:
                pragma_map[pragma] = new_pragma
        return pragma_map

    def transform_module(self, module, **kwargs):
        if self.pmapper is None:
            return
        loki_pragmas = [pragma for pragma in FindNodes(Pragma).visit(module.spec) if pragma.keyword.lower() == 'loki']
        pragma_map = self._create_pragma_map(loki_pragmas)

        module.spec = Transformer(pragma_map).visit(module.spec)

    def transform_subroutine(self, routine, **kwargs):
        if self.pmapper is None:
            return
        loki_pragmas = [pragma for pragma in FindNodes(Pragma).visit(routine.ir) if pragma.keyword.lower() == 'loki']
        pragma_map = self._create_pragma_map(loki_pragmas)

        routine.spec = Transformer(pragma_map).visit(routine.spec)
        routine.body = Transformer(pragma_map).visit(routine.body)
        for member in routine.members:
            self.transform_subroutine(member, **kwargs)
