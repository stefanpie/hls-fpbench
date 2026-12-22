import sys

# Older versions lack features the translator needs. Without this check it
# records them as per-kernel failures and silently writes a partial dataset.
if sys.version_info < (3, 10):
    sys.exit(f"Python 3.10 or newer is required, not {sys.version.split()[0]}")
