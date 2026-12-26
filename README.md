# Padwork

A midi software that specializes in turning music files into separated libraries, ready to play.

Give Padwork a song. It takes the recording apart into its single sounds, every drum hit, bass note, chord and voice, and puts each one on its own pad of a Novation Launchpad MK2. Then you play the song yourself.

![Padwork with the demo groove on the board](docs/window.png)

## What you need

- Windows 10 or 11, 64-bit
- A Novation Launchpad MK2. Without one, you can click the pads with the mouse.
- About 8 GB of memory and 5 GB of free disk space. An NVIDIA graphics card is not needed, but it makes taking songs apart much faster. With one, plan for 12 GB of disk space.

## Install

1. On this page, press **Code**, then **Download ZIP**, and unzip it anywhere.
2. Plug in the Launchpad and close other programs that use it, such as Ableton.
3. Double-click **Start Padwork**.

The first start fetches Python and the parts Padwork runs on: about 350 MB, or about 3 GB with an NVIDIA card. Your first song also fetches the splitter (2 GB). After that, Padwork needs no internet, and your songs never leave your PC.

If Windows says it protected your PC, choose **More info**, then **Run anyway**. It says that because the program is not signed by a company.

A small demo groove is there to play right away. To use your own music, press **Add songs** or drop files into the window. MP3, M4A, WAV, FLAC, OGG, WMA and AIFF all work.

To update, download the ZIP again. Your boards and settings are kept elsewhere and stay.

## Playing

| | |
| --- | --- |
| Pads | Play the sounds. The bar on each pad shows how clean the sound is. |
| Top buttons | Pages: Main first, then one page for every layer. |
| Right buttons | Play, Restart, Slower, Original (hold it to compare), Stop, Backing (you alone, or with the song), Mode, Record |

There are three modes:

- **Listen:** the app plays the song and shows which pad is which.
- **Play along:** you play the layers marked You, and the app plays the rest.
- **Wait for me:** the song stops at each of your pads until you press it.

## If the pads light up but presses do nothing

Windows 11 has a new MIDI system. It can throw away every press from a device that runs on its maker's own driver, while the lights keep working ([Microsoft's report](https://github.com/microsoft/MIDI/issues/1146)). This is known to happen with Novation USB Midi 2.29.0.77 on Windows 11 26H2, and uninstalling that driver fixes it. The Launchpad MK2 works without it:

1. Open **Settings > Apps > Installed apps** and search for Novation.
2. Uninstall **Novation USB Midi**. Other Novation gear can still need it, for example the first Launchpad from 2009.
3. Unplug the Launchpad, plug it back in and start Padwork again.

If there is no such driver, unplug the Launchpad, restart the PC and plug it back in. When nothing arrives, Padwork says so at the bottom left, and **What helps** there shows which driver your PC uses.

## What happens to a song

1. Three neural networks split it into drums, bass, vocals and instruments, find out which instruments are playing, and take the drum kit apart.
2. In every layer, each hit and note is found and lifted out on its own. When a sound comes back, all its appearances are lined up and combined: what they share is the sound itself, and what differs is other instruments leaking in.
3. The song is rebuilt from these sounds alone and compared with the original. Sounds that were missed are searched for again, and every sound gets a clean score from 0 to 100.
4. Each sound is compared with about 670 drum sounds and 250 instruments. Where a sound came out rough, the buried parts are filled in from the closest match. You can switch every sound between **From the song**, **Repaired** and **Library**.
5. Everything goes onto the pads, colored by layer.

## Your files

Boards are kept in your Music folder, under Padwork, as ordinary files:

| | |
| --- | --- |
| `sounds` | every sound as a WAV file |
| `layers` | drums, bass, vocals, instruments and what is left over, as FLAC |
| `... - music.mid` | the song as notes |
| `... - pads.mid` | which sound plays when |
| `... .sfz` | all sounds as an instrument for SFZ samplers |
| `takes` | what you record |
| `board.json` | names, colors, timing and pages, readable as text |

## Good to know

- A finished song is one flat recording, so some traces of other instruments can remain. Kick, snare, hats, bass and voices come out cleanest. Cymbals, rare toms and single notes inside thick chords are the hardest.
- What no pad plays is kept as **Left over** and plays along, so nothing goes missing.
- The clean score is an estimate, typically 15 to 25 points off on test songs with known sounds.
- On a processor alone, a song can take an hour or more. You can keep playing other boards meanwhile.
- If the sound crackles, choose **Settings > Response > Safe**.
- To remove Padwork, delete its folder and `%LOCALAPPDATA%\Padwork`.

## Building and testing

`native/build.sh` builds the sound engine. The repo already contains a finished `pw.dll`, so this is only needed after changing `native/pw.c`.

The tests need no Launchpad and make no sound. On Windows, run them from the Padwork folder after the first start:

```
"%LOCALAPPDATA%\Padwork\python-env\Scripts\python.exe" -m unittest discover tests
```

## Credits

- Splitters: MVSep Mega 53 instruments (ZFTurbo and MVSep, MIT) and SCNet XL IHF (ZFTurbo, MIT). DrumSep 6 parts (aufr33 and jarredou) was published without a stated license. All three are downloaded with your first song and are not included here.
- Note finder: Basic Pitch (Spotify, Apache 2.0)
- Library: GeneralUser GS (S. Christian Collins) and Sonic Pi samples (CC0)
- Sound: miniaudio (David Reid) and TinySoundFont (Bernhard Schelling, MIT)
- Font: Barlow (Jeremy Tribby, SIL Open Font License)

Padwork is under the MIT License. The licenses of everything it includes are in [THIRD_PARTY_LICENSES.txt](THIRD_PARTY_LICENSES.txt).

Launchpad and Novation are trademarks of Focusrite Audio Engineering. This project is not made or endorsed by them.
