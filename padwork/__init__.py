"""Padwork: takes a song apart into its single sounds and puts each one on its own Launchpad pad."""
import os
import sys

if sys.platform == 'win32':                                 # Microsoft's runtime files come along, so nothing has to be installed by hand
    _runtime = os.path.join(sys.prefix, 'Scripts')
    if os.path.exists(os.path.join(_runtime, 'vcruntime140_threads.dll')):
        _keep = os.add_dll_directory(_runtime)
