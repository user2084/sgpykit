from sgpykit.main import *
from sgpykit.tools.converter_functions import *
from sgpykit.tools.idxset_functions import *
from sgpykit.tools.knots_functions import *
from sgpykit.tools.lev2knots_functions import *
from sgpykit.tools.polynomials_functions import *
from sgpykit.tools.rescaling_functions import *
from sgpykit.tools.type_and_property_check_functions import *
from sgpykit.src import *

from sgpykit.util import misc
from sgpykit.util import matlab
from sgpykit.util.parallel import ParallelContext
from .util.log import (
    logger,
    set_logger_basic_format,
    set_logger_custom_format,
    set_logger_info_level,
    set_logger_debug_level,
    set_logger_custom_level,
)

from sgpykit.util.plot import figure_create, clear, plot

__version__ = "0.3.0b1"


def _build_all() -> list:
    """Compose the root ``__all__`` from the subpackage ``__all__`` lists.

    The root ``__all__`` is the authoritative public API contract for type
    checkers, LSPs, ``help()``, and coding agents (and gates
    ``from sgpykit import *``). Composing it programmatically keeps each name
    declared exactly once in its subpackage's init.
    """
    from sgpykit import main, src
    from sgpykit.tools import (converter_functions, idxset_functions, knots_functions,
                               lev2knots_functions, polynomials_functions,
                               rescaling_functions, type_and_property_check_functions)
    return (list(main.__all__) + list(src.__all__)
            + list(converter_functions.__all__) + list(idxset_functions.__all__)
            + list(knots_functions.__all__) + list(lev2knots_functions.__all__)
            + list(polynomials_functions.__all__) + list(rescaling_functions.__all__)
            + list(type_and_property_check_functions.__all__)
            + [
                # modules bound as attributes
                "misc",
                "matlab",
                # util.parallel
                "ParallelContext",
                # util.log
                "logger",
                "set_logger_basic_format",
                "set_logger_custom_format",
                "set_logger_info_level",
                "set_logger_debug_level",
                "set_logger_custom_level",
                # util.plot
                "figure_create",
                "clear",
                "plot",
                # metadata
                "__version__",
            ])


__all__ = _build_all()
del _build_all
