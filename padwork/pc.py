"""What this PC runs the Launchpad with. It goes into log.txt, and it decides which advice the window gives."""
import re
import sys

LAUNCHPAD = re.compile(r'VID_1235&PID_00(69|6[A-F]|7[0-8])', re.I)     # Novation's numbers for the Launchpad MK2, one for each device ID


def _read(key, name):
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as k:
            return winreg.QueryValueEx(k, name)[0]
    except OSError:
        return None


def _below(key):
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as k:
            return [winreg.EnumKey(k, i) for i in range(winreg.QueryInfoKey(k)[0])]
    except OSError:
        return []


def _plugged_in(device):
    import ctypes
    n = ctypes.c_uint32()
    try:
        return ctypes.WinDLL('cfgmgr32').CM_Locate_DevNodeW(ctypes.byref(n), device, 0) == 0
    except (OSError, AttributeError):
        return False


def launchpad_drivers():
    """the driver of every Launchpad MK2 this PC knows: dicts(maker, version, service, file, here). Plugged in ones come first."""
    if sys.platform != 'win32':
        return []
    out = []
    usb = r'SYSTEM\CurrentControlSet\Enum\USB'
    for kind in _below(usb):
        if not LAUNCHPAD.match(kind):
            continue
        for one in _below(rf'{usb}\{kind}'):
            key = rf'{usb}\{kind}\{one}'
            service, driver = _read(key, 'Service'), _read(key, 'Driver')
            if not driver or str(service).lower() == 'usbccgp':
                continue                                    # usbccgp only splits a device into its parts, which are listed separately
            c = rf'SYSTEM\CurrentControlSet\Control\Class\{driver}'
            out.append(dict(maker=str(_read(c, 'ProviderName') or 'unknown'), version=str(_read(c, 'DriverVersion') or '?'),
                            service=str(service), file=str(_read(c, 'InfPath') or '?'), here=_plugged_in(rf'USB\{kind}\{one}')))
    return sorted(out, key=lambda d: not d['here'])


def makers_driver():
    """the driver of the Launchpad when it is not Windows' own, or None"""
    d = launchpad_drivers()[:1]
    return d[0] if d and d[0]['maker'] != 'unknown' and not d[0]['maker'].lower().startswith('microsoft') else None


def windows():
    """version of Windows and of its MIDI system, for the log"""
    if sys.platform != 'win32':
        import platform
        try:
            name = platform.freedesktop_os_release().get('PRETTY_NAME', '')
        except OSError:
            name = ''
        return f'{name} Linux {platform.release()}'.strip()
    w = r'SOFTWARE\Microsoft\Windows NT\CurrentVersion'
    v = sys.getwindowsversion()
    t = f"Windows {_read(w, 'DisplayVersion') or ''} {v.major}.{v.minor}.{v.build}.{_read(w, 'UBR') or 0}"
    midi = [f"{n}={_read(w + chr(92) + 'Drivers32', n)}" for n in ('midi', 'midi1', 'midi2') if _read(w + chr(92) + 'Drivers32', n)]
    return f"{t}, {' '.join(midi) or 'no MIDI entries'}"


def report():
    if sys.platform != 'win32':
        return windows()
    d = '; '.join(f"{q['maker']} {q['version']} ({q['service']}, {q['file']}{'' if q['here'] else ', not plugged in now'})" for q in launchpad_drivers()) or 'none found'
    return f'{windows()}, Launchpad driver: {d}'
