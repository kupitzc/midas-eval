"""``python -m hibayes_midas`` prints the plugin path to put in HiBayES configs."""

from pathlib import Path

shim = Path(__file__).resolve().parent / "_plugin.py"
print(shim)
