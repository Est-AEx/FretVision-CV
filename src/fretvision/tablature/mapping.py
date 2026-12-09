
def candidate_positions(midi_note, open_string_midis, max_fret=24):
    out = []
    for index, open_midi in enumerate(open_string_midis):
        fret = int(midi_note - open_midi)
        if 0 <= fret <= max_fret:
            out.append((index, fret))
    return out

def choose_position(midi_note, open_string_midis, max_fret=24):
    candidates = candidate_positions(midi_note, open_string_midis, max_fret)
    return candidates[0] if candidates else None
