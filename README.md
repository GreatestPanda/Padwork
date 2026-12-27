# Padwork

A midi software that specializes in turning music files into separated libraries, ready to play.

Give Padwork a song. It takes the recording apart into its single sounds, every drum hit, bass note, chord and sung line, and puts each one on its own pad of a Novation Launchpad MK2. The pads show what they play, down to the words of the lyrics. Then you play the song yourself, with the real sounds of the recording.

![Padwork with the demo groove on the board](docs/window.png)

## What you need

- Windows 10 or 11, 64-bit, or a [Steam Deck](#on-a-steam-deck)
- A Novation Launchpad MK2. Without one, you can click the pads with the mouse or tap them on a touchscreen.
- About 8 GB of memory and 6 GB of free disk space. An NVIDIA graphics card is not needed, but it makes taking songs apart much faster. With one, plan for 13 GB of disk space.

## Install

1. On this page, press **Code**, then **Download ZIP**, and unzip it anywhere.
2. Plug in the Launchpad and close other programs that use it, such as Ableton.
3. Double-click **Start Padwork**.

The first start fetches Python and the parts Padwork runs on: about 350 MB, or about 3 GB with an NVIDIA card. Your first song also fetches the splitter (2 GB) and the lyrics reader (490 MB). After that, Padwork needs no internet, and your songs never leave your PC.

If Windows says it protected your PC, choose **More info**, then **Run anyway**. It says that because the program is not signed by a company.

A small demo groove is there to play right away. To use your own music, press **Add songs** or drop files into the window. MP3, M4A, WAV, FLAC, OGG, WMA and AIFF all work.

To update, download the ZIP again. Your boards and settings are kept elsewhere and stay.

## On a Steam Deck

In Desktop Mode, open Konsole and paste this line:

```
curl -fsSL https://raw.githubusercontent.com/GreatestPanda/Padwork/main/steamdeck.sh | bash
```

It puts Padwork into your home folder, needs no password, and adds an icon to the desktop and an entry to your Steam library for Gaming Mode. To update, run the same line again.

- **Launchpad:** connect it with a USB-C adapter, a hub or a dock. It needs no driver. Padwork can also be played on the screen alone.
- **Big view:** on the Deck, Padwork fills the screen with the board. **Small view** (F11) shows the rest: adding songs, layers, single sounds and recording. The big view also works on Windows.
- **Several fingers at once:** in Gaming Mode, Steam turns touches into mouse clicks, so only one finger counts. To change that, press the Steam button and go to **Controller settings > Edit layout > Action sets > Default**, then the gear, **Add always-on command > Add command > System > Touchscreen native support**.
- **Songs:** the Deck can take songs apart too, but it has only its processor for that, so plan for an hour or more. It is quicker to copy finished boards over: every folder in Music/Padwork is one board, and boards from a PC work on the Deck as they are.
- **To remove it:** delete `~/.local/share/Padwork` and the icon.

This version is new and has not been tried on a real Deck yet. The same line also installs Padwork on other 64-bit Linux PCs.

## Playing

| | |
| --- | --- |
| Pads | Play the sounds. The bar on each pad shows how clearly its sound stands out from the rest of the song. |
| Top buttons | Pages: Main first, then one page for every layer. |
| Right buttons | Play, Restart, Slower, Original (hold it to compare), Stop, Backing (you alone, or with the song), Mode, Record |

There are three modes:

- **Listen:** the app plays the song and shows which pad is which.
- **Play along:** you play the layers marked You, and the app plays the rest.
- **Wait for me:** the song stops at each of your pads until you press it.

When you play along, a pad plays the piece that belongs to that place in the song, so the third verse sounds like the third verse. On its own, a pad plays the clearest example of its sound.

Vocals can be played line by line or word by word, and instruments as whole chords or note by note, where the notes can be told apart. **Lines / Words** and **Chords / Notes** next to the layer switch between them.

## If the pads light up but presses do nothing

Windows 11 has a new MIDI system. It can stop passing on presses while the lights keep working, for example after the PC has slept. Padwork asks the Launchpad every two seconds whether it can still be heard, and connects again when the answers stop. If the window still says that no presses arrive:

1. Unplug the Launchpad and plug it back in. Padwork notices that by itself.
2. If that does not help, look for a driver from Novation: open **Settings > Apps > Installed apps** and search for Novation. Windows 11 can throw away every press from a device that runs on its maker's own driver ([Microsoft's report](https://github.com/microsoft/MIDI/issues/1146)). The Launchpad MK2 works without one, so uninstall **Novation USB Midi** and plug the Launchpad in again. Other Novation gear can still need that driver, for example the first Launchpad from 2009.
3. Close other programs that use MIDI, also browser tabs, and restart the PC.

**More help** in the window has a button that copies what your PC reports about the connection.

## What happens to a song

1. Three neural networks split it into drums, bass, vocals and every kind of instrument, and take the drum kit apart.
2. Each of these layers is cut wherever something new begins: at every drum hit, every stroke of an instrument, every line that is sung. Every moment of every layer goes to exactly one piece, so the pieces add up to the song again. Nothing is imitated.
3. Pieces that are the same drum, chord or line share a pad. Where the notes of an instrument can be told apart, each note also gets a pad of its own.
4. The lyrics reader listens to the separated voice and writes the words on the pads. It knows 25 European languages.
5. Every drum, note and chord is compared with about 670 drum sounds and 250 instruments. If you like the clean version better, switch a pad from **From the song** to **Library**.

All of this happens on your own computer.

## Your files

Boards are kept in your Music folder, under Padwork, as ordinary files. A song takes about 100 MB per minute.

| | |
| --- | --- |
| `sounds` | the sound of every pad as a WAV file |
| `pieces` | every place in the song, cut out, layer by layer (FLAC) |
| `layers` | drums, bass, vocals, every instrument and what is left over (FLAC) |
| `... - music.mid` | the song as notes |
| `... - pads.mid` | which pad plays when |
| `... .sfz` | all pads as an instrument for SFZ samplers |
| `takes` | what you record |
| `board.json` | names, colors, timing and pieces, readable as text |

## Good to know

- With all layers on, a board sounds like the original. How well a single layer stands alone depends on the song: drums, bass and voices come out cleanest, and quiet instruments behind loud ones are the hardest.
- The clean score says how much of what is heard at a pad's pitches and moments is really that sound.
- The reader mishears words now and then, above all in dense choruses and in shouts of a single word. You can rename every pad.
- Boards from the first version still open, but they sound rougher. Add the song again to get the new quality.
- On a processor alone, a song can take an hour or more, so keep a laptop plugged in: on battery, it works much more slowly. You can play other boards meanwhile. If you close Padwork, it goes on from there the next time.
- If the sound crackles, choose **Settings > Response > Safe**.
- To remove Padwork from Windows, delete its folder and `%LOCALAPPDATA%\Padwork`.

## Building and testing

`native/build.sh` builds the sound engine. The repo already contains it for Windows (`pw.dll`) and Linux (`libpw.so`), so this is only needed after changing `native/pw.c`.

The tests need no Launchpad and make no sound. On Windows, run them from the Padwork folder after the first start:

```
"%LOCALAPPDATA%\Padwork\python-env\Scripts\python.exe" -m unittest discover tests
```

## Credits

- Splitters: MVSep Mega 53 instruments (ZFTurbo and MVSep, MIT) and SCNet XL IHF (ZFTurbo, MIT). DrumSep 6 parts (aufr33 and jarredou) was published without a stated license. All three are downloaded with your first song and are not included here.
- Lyrics reader: Parakeet TDT 0.6B v3 (NVIDIA, CC BY 4.0), in the version for ONNX by the sherpa-onnx project (Apache 2.0). It is downloaded with your first song and not included here.
- Note finder: Basic Pitch (Spotify, Apache 2.0)
- Library: GeneralUser GS (S. Christian Collins) and Sonic Pi samples (CC0)
- Sound: miniaudio (David Reid) and TinySoundFont (Bernhard Schelling, MIT)
- Font: Barlow (Jeremy Tribby, SIL Open Font License)

Padwork is under the MIT License. The licenses of everything it includes are in [THIRD_PARTY_LICENSES.txt](THIRD_PARTY_LICENSES.txt).

Launchpad and Novation are trademarks of Focusrite Audio Engineering. This project is not made or endorsed by them.
