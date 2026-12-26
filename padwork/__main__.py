import sys


def cannot_start():
    """there is no console to complain in, so say it in a message box"""
    import os
    import traceback
    text = traceback.format_exc()
    if sys.platform != 'win32':
        print(text)
        return
    import ctypes
    where = os.path.join(os.environ.get('LOCALAPPDATA', '.'), 'Padwork', 'log.txt')
    try:
        with open(where, 'a', encoding='utf-8') as f:
            f.write(text)
    except OSError:
        pass
    ctypes.windll.user32.MessageBoxW(None, f'Padwork could not start.\n\n{text[-1200:]}\nThis is also in {where}', 'Padwork', 0x10)


try:
    from .app import main
    code = main()
except Exception:
    cannot_start()
    code = 1
sys.exit(code)
