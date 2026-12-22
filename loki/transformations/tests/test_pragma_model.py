# SPDX-FileCopyrightText: 2018 European Centre for Medium-Range Weather Forecasts (ECMWF)
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileComment: In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import pytest

from loki import Module, Subroutine, as_tuple
from loki.frontend import available_frontends
from loki.ir import FindNodes, Pragma, Section

from loki.transformations import PragmaModelTransformation

def check_pragma(pragma, keyword, content, check_for_equality=True):
    assert pragma.keyword == keyword
    if check_for_equality:
        assert pragma.content == content
    else:
        for _content in as_tuple(content):
            assert _content in pragma.content

@pytest.mark.parametrize('frontend', available_frontends())
@pytest.mark.parametrize('directive', [False, 'openacc', 'omp-gpu'])
@pytest.mark.parametrize('keep_loki_pragmas', [True, False])
@pytest.mark.parametrize('emit_thread_limit', [True, False])
def test_transform_pragma_model(tmp_path, frontend, directive, keep_loki_pragmas, emit_thread_limit):
    """
    Test Pragma model trafo for different directives/flavors.
    """
    fcode_mod = """
    module some_mod
      integer :: a, b
      !$loki create device(a, b)
    end module some_mod
    """.strip()

    fcode = """
subroutine some_func(ret)
  implicit none
  integer, intent(out) :: ret
  integer :: tmp1, tmp2, tmp3, tmp4, jk

  !$loki create device(tmp1, tmp2)
  !$loki update device(tmp1) host(tmp2)
  !$loki unstructured-data in(tmp1, tmp2) create(tmp3, tmp4) attach(tmp1)
  !$loki exit-unstructured-data out(tmp2, tmp3, tmp4) detach(tmp1) delete(tmp1) finalize
  !$loki structured-data in(tmp1) out(tmp2) inout(tmp3) create(tmp4)
  !$loki end structured-data in(tmp1) out(tmp2) inout(tmp3) create(tmp4)
  !$loki loop gang private(tmp1) vlength(128)
  !$loki end loop gang
  !$loki loop vector private(tmp2)
  !$loki end loop vector
  !$loki loop seq
  !$loki end loop seq
  !$loki routine vector
  !$loki routine seq
  !$loki device-present vars(tmp1, tmp2)
  !$loki end device-present vars(tmp1, tmp2)
  !$loki device-ptr vars(tmp1, tmp2)
  !$loki end device-ptr vars(tmp1, tmp2)
  !$loki unmapped-directive whatever(tmp1) foo(tmp2)
  ! misspelled by purpose
  !$loki create drvice(tmp1)
  !$loki structured-data present(tmp3, tmp4)
  !$loki end structured-data
  !$loki structured-data in(tmp1) present(tmp3, tmp4)
  !$loki end structured-data
  !$loki loop gang vector collapse(3) private(tmp1, tmp2) present(tmp3) in(tmp4)
  !$loki end loop gang vector
  !$loki loop parallel collapse(2) private(tmp1) present(tmp3)
  !$loki end loop parallel
  !$loki host-data use-device(tmp1)
  !$loki end host-data
  !$loki serial present(tmp1)
  !$loki end serial

contains
  subroutine member_func()
    !$loki routine seq
  end subroutine member_func
end subroutine some_func
    """.strip()

    routine = Subroutine.from_source(fcode, frontend=frontend, xmods=[tmp_path])
    module = Module.from_source(fcode_mod, frontend=frontend, xmods=[tmp_path])

    pragma_model_trafo = PragmaModelTransformation(directive=directive,
            keep_loki_pragmas=keep_loki_pragmas, emit_thread_limit=emit_thread_limit)
    pragma_model_trafo.transform_subroutine(routine)
    pragma_model_trafo.transform_module(module)

    # CHECK MODULE
    pragmas = FindNodes(Pragma).visit(module.spec)
    if directive == 'openacc':
        check_pragma(pragmas[0], 'acc', 'declare create(a, b)')
    if directive == 'omp-gpu':
        check_pragma(pragmas[0], 'omp', 'declare target(a, b)')
    if directive is False and keep_loki_pragmas:
        check_pragma(pragmas[0], 'loki', 'create device(a, b)')

    # CHECK ROUTINE
    pragmas = FindNodes(Pragma).visit(routine.ir)
    if directive == 'openacc':
        args = (('acc', 'declare create(tmp1, tmp2)'),
                ('acc', ('update', 'device(tmp1)', 'self(tmp2)'), False),
                ('acc', ('enter data', 'copyin(tmp1, tmp2)', 'create(tmp3, tmp4)', 'attach(tmp1)'), False),
                ('acc', ('exit data', 'copyout(tmp2, tmp3, tmp4)', 'detach(tmp1)', 'delete(tmp1)', 'finalize'), False),
                ('acc', ('data', 'copyin(tmp1)', 'copy(tmp3)', 'copyout(tmp2)', 'create(tmp4)'), False),
                ('acc', 'end data'),
                ('acc', ('parallel loop gang', 'private(tmp1)', 'vector_length(128)'), False),
                ('acc', 'end parallel loop'),
                ('acc', ('loop vector', 'private(tmp2)'), False),
                ('loki', 'end loop vector'),
                ('acc', 'loop seq'),
                ('loki', 'end loop seq'),
                ('acc', 'routine vector'),
                ('acc', 'routine seq'),
                ('acc', 'data present(tmp1, tmp2)'),
                ('acc', 'end data'),
                ('acc', 'data deviceptr(tmp1, tmp2)'),
                ('acc', 'end data'),
                ('loki', 'unmapped-directive whatever(tmp1) foo(tmp2)'),
                ('loki', 'create drvice(tmp1)'),
                ('acc', 'data present(tmp3, tmp4)'),
                ('acc', 'end data'),
                ('acc', ('data', 'copyin(tmp1)', 'present(tmp3, tmp4)'), False),
                ('acc', 'end data'),
                ('acc', ('parallel loop gang vector', 'collapse(3)', 'private(tmp1, tmp2)',
                         'copyin(tmp4)', 'present(tmp3)'), False),
                ('acc', 'end parallel loop'),
                ('acc', ('parallel loop', 'collapse(2)', 'private(tmp1)', 'present(tmp3)'), False),
                ('acc', 'end parallel loop'),
                ('acc', 'host_data use_device(tmp1)'),
                ('acc', 'end host_data'),
                ('acc', 'serial present(tmp1)'),
                ('acc', 'end serial'))
    if directive == 'omp-gpu':
        thread_limit = ' thread_limit(128)' if emit_thread_limit else ''
        args = (('omp', 'declare target(tmp1, tmp2)'),
                ('omp', ('target update', 'to(tmp1)', 'from(tmp2)'), False),
                ('omp', ('target enter data', 'map(to: tmp1, tmp2)', 'map(alloc: tmp3, tmp4)'), False),
                ('omp', ('target exit data', 'map(from: tmp2, tmp3, tmp4)', 'map(delete: tmp1)'), False),
                ('omp', ('target data', 'map(to: tmp1)', 'map(tofrom: tmp3)',
                    'map(from: tmp2)', 'map(alloc: tmp4)'), False),
                ('omp', 'end target data'),
                ('omp', f'target teams distribute{thread_limit}'),
                ('omp', 'end target teams distribute'),
                ('omp', 'parallel do'),
                ('omp', 'end parallel do'),
                ('loki', 'loop seq'),
                ('loki', 'end loop seq'),
                ('loki', 'routine vector'),
                ('omp', 'declare target'),
                ('loki', ('device-present', 'vars(tmp1, tmp2)'), False),
                ('loki', ('end device-present', 'vars(tmp1, tmp2)'), False),
                ('loki', ('device-ptr', 'vars(tmp1, tmp2)'), False),
                ('loki', ('end device-ptr', 'vars(tmp1, tmp2)'), False),
                ('loki', 'unmapped-directive whatever(tmp1) foo(tmp2)'),
                ('loki', 'create drvice(tmp1)'),
                ('omp', 'target data map(to: tmp3, tmp4)'),
                ('omp', 'end target data'),
                ('omp', ('target data', 'map(to: tmp1, tmp3, tmp4)'), False),
                ('omp', 'end target data'),
                ('omp', ('target teams distribute parallel do', 'collapse(3)', 'private(tmp1, tmp2)',
                         'map(to: tmp4, tmp3)'), False),
                ('omp', 'end target teams distribute parallel do'),
                ('omp', ('target teams distribute parallel do', 'collapse(2)', 'private(tmp1)',
                         'map(to: tmp3)'), False),
                ('omp', 'end target teams distribute parallel do'),
                ('omp', 'target data use_device_addr(tmp1)'),
                ('omp', 'end target data'),
                ('omp', 'target map(to: tmp1)'),
                ('omp', 'end target'))
    if directive is False:
        args = (('loki', 'create device(tmp1, tmp2)'),
                ('loki', ('update', 'device(tmp1)', 'host(tmp2)'), False),
                ('loki', ('unstructured-data', 'in(tmp1, tmp2)', 'create(tmp3, tmp4)', 'attach(tmp1)', ), False),
                ('loki', ('exit-unstructured-data', 'out(tmp2, tmp3, tmp4)', 'detach(tmp1)', 'delete(tmp1)',
                          'finalize'), False),
                ('loki', ('structured-data', 'in(tmp1)', 'out(tmp2)', 'inout(tmp3)', 'create(tmp4)'), False),
                ('loki', ('end structured-data', 'in(tmp1)', 'out(tmp2)', 'inout(tmp3)', 'create(tmp4)'), False),
                ('loki', ('loop gang', 'private(tmp1)', 'vlength(128)'), False),
                ('loki', 'end loop gang'),
                ('loki', ('loop vector', 'private(tmp2)'), False),
                ('loki', 'end loop vector'),
                ('loki', 'loop seq'),
                ('loki', 'end loop seq'),
                ('loki', 'routine vector'),
                ('loki', 'routine seq'),
                ('loki', ('device-present', 'vars(tmp1, tmp2)'), False),
                ('loki', ('end device-present', 'vars(tmp1, tmp2)'), False),
                ('loki', ('device-ptr', 'vars(tmp1, tmp2)'), False),
                ('loki', ('end device-ptr', 'vars(tmp1, tmp2)'), False),
                ('loki', 'unmapped-directive whatever(tmp1) foo(tmp2)'),
                ('loki', 'create drvice(tmp1)'),
                ('loki', 'structured-data present(tmp3, tmp4)'),
                ('loki', 'end structured-data'),
                ('loki', ('structured-data', 'in(tmp1)', 'present(tmp3, tmp4)'), False),
                ('loki', 'end structured-data'),
                ('loki', ('loop gang vector', 'collapse(3)', 'private(tmp1, tmp2)',
                          'present(tmp3)', 'in(tmp4)'), False),
                ('loki', 'end loop gang vector'),
                ('loki', ('loop parallel', 'collapse(2)', 'private(tmp1)', 'present(tmp3)'), False),
                ('loki', 'end loop parallel'),
                ('loki', 'host-data use-device(tmp1)'),
                ('loki', 'end host-data'),
                ('loki', 'serial present(tmp1)'),
                ('loki', 'end serial'))

    if not keep_loki_pragmas:
        args = tuple(arg for arg in args if arg[0] != 'loki')

    for pragma, _args in zip(pragmas, args):
        check_pragma(pragma, *_args)

    # CHECK MEMBER ROUTINE
    member_pragmas = FindNodes(Pragma).visit(routine.members[0].ir)
    if directive == 'openacc':
        check_pragma(member_pragmas[0], 'acc', 'routine seq')
    if directive == 'omp-gpu':
        check_pragma(member_pragmas[0], 'omp', 'declare target')
    if directive is False and keep_loki_pragmas:
        check_pragma(member_pragmas[0], 'loki', 'routine seq')


@pytest.mark.parametrize('directive', [False, 'openacc', 'omp-gpu', 'openmp'])
@pytest.mark.parametrize('emit_thread_limit', [True, False])
def test_transform_pragma_model_gang_vector(directive, emit_thread_limit):
    """Combined gang/vector loops retain the parallel construct and clauses."""
    pragma = Pragma(keyword='loki', content='loop gang vector collapse(2) vlength(32) async(1)')
    routine = Subroutine(name='driver', body=Section(body=(
        pragma, Pragma(keyword='loki', content='end loop gang vector')
    )))
    transform = PragmaModelTransformation(directive=directive, emit_thread_limit=emit_thread_limit)
    if directive == 'openmp':
        with pytest.raises(NotImplementedError, match='Combined gang/vector'):
            transform.transform_subroutine(routine)
        return
    transform.transform_subroutine(routine)
    pragmas = FindNodes(Pragma).visit(routine.body)
    if directive == 'openacc':
        check_pragma(pragmas[0], 'acc', 'parallel loop gang vector collapse(2) vector_length(32) async(1)')
        check_pragma(pragmas[1], 'acc', 'end parallel loop')
    elif directive == 'omp-gpu':
        thread_limit = ' thread_limit(32)' if emit_thread_limit else ''
        check_pragma(pragmas[0], 'omp', f'target teams distribute parallel do collapse(2){thread_limit}')
        check_pragma(pragmas[1], 'omp', 'end target teams distribute parallel do')
    else:
        assert pragmas[0] == pragma
