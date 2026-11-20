"""Integration grids and saved observation grids need not be the same."""
from copy import deepcopy
import math


def positive_integer(value, name):
    if isinstance(value, bool) or int(value) != value or value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return int(value)


def choose_integration_Nt(d, T=1., a_u=3., Nt=None, output_Nt=None):
    """Choose a stable default, or validate an explicitly requested solver grid."""
    if d < 2 or int(d) != d or not math.isfinite(T) or T <= 0:
        raise ValueError('Require integer d >= 2 and positive finite T')
    if not math.isfinite(a_u) or a_u < 2:
        raise ValueError('a_u must be finite and >= 2')
    minimum = max(1, math.ceil(T * (d - 1) * a_u - 1e-12))
    output_Nt = None if output_Nt is None else positive_integer(output_Nt, 'output_Nt')
    if Nt is None:
        Nt = max(200, minimum)
        if output_Nt is not None:
            Nt = math.ceil(Nt / output_Nt) * output_Nt
    Nt = positive_integer(Nt, 'Nt')
    if Nt < minimum:
        raise ValueError(f'Nt={Nt} is too small for d={d}: require Nt >= {minimum} '
                         '(T * (d-1) * a_u); this is a stability bound, not an accuracy guarantee')
    if output_Nt is not None and Nt % output_Nt:
        raise ValueError('output_Nt must divide the integration Nt')
    return Nt


def integration_model_args(metadata, Nt=None):
    args = deepcopy(metadata['model'])
    output_Nt = positive_integer(args['Nt'], 'saved Nt')
    integration = metadata.get('integration', {})
    if integration.get('output_Nt', output_Nt) != output_Nt:
        raise ValueError('Saved grid and integration metadata disagree')
    args['Nt'] = choose_integration_Nt(
        args['d'], args['T'], args.get('a_u', 3.),
        integration.get('Nt', output_Nt) if Nt is None else Nt, output_Nt)
    return args
