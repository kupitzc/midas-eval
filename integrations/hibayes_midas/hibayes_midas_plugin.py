"""Point any HiBayES config section's ``path:`` here to register every hibayes_midas component.

HiBayES imports custom code by file path. This shim imports the installed
``hibayes_midas`` package, whose import registers its extractors, processors,
checkers, models and communicators.
"""

import hibayes_midas  # noqa: F401
