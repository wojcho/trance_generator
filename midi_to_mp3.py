import json
import shutil
import subprocess
from pathlib import Path
from src.helpers.project_root import PROJECT_ROOT


# --------------------------------------------------
# Configuration
# --------------------------------------------------

MEDIA_DIR = (PROJECT_ROOT / "media").resolve()

TEMPLATE = MEDIA_DIR / "template.synkopa"
MIDI = MEDIA_DIR / "output.mid"

WORKING = MEDIA_DIR / "working.synkopa"
OUTPUT = MEDIA_DIR / "output.mp3"

PATTERN_ID = 1
MP3_BITRATE = 320

# General MIDI program numbers
PROGRAM_SYNTH_BASS_1 = 38
PROGRAM_LEAD_1_SQUARE = 80
PROGRAM_PAD_1_NEW_AGE = 88

SAMPLE_UNCHANGED_PITCH = 60


TRACKS = (
    ("kick",       1, None,                       SAMPLE_UNCHANGED_PITCH),
    ("clap",       2, None,                       SAMPLE_UNCHANGED_PITCH),
    ("open_hh",    3, None,                       SAMPLE_UNCHANGED_PITCH),
    ("closed_hh",  4, None,                       SAMPLE_UNCHANGED_PITCH),
    ("bass",       5, PROGRAM_SYNTH_BASS_1,       None),
    ("lead",       6, PROGRAM_LEAD_1_SQUARE,      None),
    ("chords",     7, PROGRAM_PAD_1_NEW_AGE,      None),
)


# --------------------------------------------------
# CLI helper
# --------------------------------------------------

def synkopa(*args):
    command = ["synkopa", *map(str, args)]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Synkopa command failed:\n"
            f"{' '.join(command)}\n\n"
            f"STDOUT:\n{result.stdout}\n\n"
            f"STDERR:\n{result.stderr}"
        )

    return result.stdout


def synkopa_json(*args):
    output = synkopa(*args)

    try:
        return json.loads(output)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Expected JSON from Synkopa:\n{output}"
        ) from exc


# --------------------------------------------------
# Validation
# --------------------------------------------------

def validate_files():
    if not TEMPLATE.is_file():
        raise FileNotFoundError(TEMPLATE)

    if not MIDI.is_file():
        raise FileNotFoundError(MIDI)


# --------------------------------------------------
# MIDI / project inspection
# --------------------------------------------------

def inspect_midi():
    print("\nInspecting MIDI...")

    info = synkopa_json(
        "-p", WORKING,
        "midi", "inspect", MIDI
    )

    print(f"Tempo: {info['bpm']} BPM")
    print(f"Duration: {info['end']} beats")
    print(f"Parts: {len(info['parts'])}")

    return info


def inspect_project():
    print("\nInspecting Synkopa project...")

    info = synkopa_json(
        "-p", WORKING,
        "context", "--full"
    )

    project = info["project"]

    print(f"Project BPM: {project['bpm']}")
    print(f"Patterns: {len(project['patterns'])}")
    print(f"Channels: {len(project['channels'])}")

    return project


# --------------------------------------------------
# Resolve MIDI parts to Synkopa channels
# --------------------------------------------------

def build_mapping(midi_info, project):
    midi_parts = {
        part["name"]: part
        for part in midi_info["parts"]
    }

    project_channels = {
        channel["name"]: channel
        for channel in project["channels"]
    }

    mapping = []

    for name, midi_channel, program, drum_note in TRACKS:

        if name not in midi_parts:
            raise ValueError(
                f"MIDI part not found: {name}"
            )

        if name not in project_channels:
            raise ValueError(
                f"Synkopa channel not found: {name}"
            )

        part = midi_parts[name]
        channel = project_channels[name]

        # Verify MIDI channel.
        if part["channel"] != midi_channel:
            raise ValueError(
                f"{name}: expected MIDI channel "
                f"{midi_channel}, got {part['channel']}"
            )

        # Verify GM program for melodic instruments.
        if program is not None and part["program"] != program:
            raise ValueError(
                f"{name}: expected GM program "
                f"{program}, got {part['program']}"
            )

        # Verify drum note.
        if drum_note is not None:
            if (
                part["lowest"] != drum_note
                or part["highest"] != drum_note
            ):
                raise ValueError(
                    f"{name}: expected MIDI note "
                    f"{drum_note}, got "
                    f"{part['lowest']}–{part['highest']}"
                )

        entry = {
            "name": name,
            "part_index": part["index"],
            "channel_id": channel["id"],
            "midi_channel": midi_channel,
            "program": program,
            "drum_note": drum_note,
        }

        mapping.append(entry)

    print("\nResolved mapping:")

    for entry in mapping:
        print(
            f"{entry['name']:12} "
            f"MIDI part={entry['part_index']} "
            f"Synkopa channel={entry['channel_id']}"
        )

    return mapping


# --------------------------------------------------
# MIDI import
# --------------------------------------------------

def import_parts(mapping):
    print("\nImporting MIDI parts...")

    for entry in mapping:

        print(f"Importing {entry['name']}...")

        result = synkopa(
            "-p", WORKING,
            "midi", "import", MIDI,
            "--parts", entry["part_index"],
            "--pattern", PATTERN_ID,
            "--ch", entry["channel_id"],
            "--replace",
        )

        print(result)


# --------------------------------------------------
# Render MP3
# --------------------------------------------------

def render_mp3():
    print("\nRendering MP3...")

    result = synkopa(
        "-p", WORKING,
        "render",
        "--out", OUTPUT,
        "--kbps", MP3_BITRATE,
    )

    print(result)

    if not OUTPUT.is_file():
        raise RuntimeError(
            "Synkopa reported success but MP3 was not created."
        )


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    validate_files()

    print("Creating working project...")

    shutil.copy2(TEMPLATE, WORKING)

    midi_info = inspect_midi()
    project = inspect_project()

    mapping = build_mapping(
        midi_info,
        project,
    )

    import_parts(mapping)

    render_mp3()

    print("\nSUCCESS")
    print(f"Project: {WORKING}")
    print(f"MP3:     {OUTPUT}")


if __name__ == "__main__":
    main()
