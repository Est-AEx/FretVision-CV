
class Tablature:
    def __init__(self, string_names=None):
        self.string_names = string_names or ["e", "B", "G", "D", "A", "E"]
        self.events = []
    def add(self, string_index, fret, timestamp_ns=None):
        if not 0 <= string_index < len(self.string_names):
            raise ValueError("Invalid string index")
        if fret < 0:
            raise ValueError("Fret cannot be negative")
        self.events.append((timestamp_ns, string_index, fret))
    def render(self):
        if not self.events:
            return "\\n".join(f"{name}|-" for name in self.string_names)
        rows = []
        for index, name in enumerate(self.string_names):
            vals = [str(fret) if string == index else "-" for _, string, fret in self.events]
            rows.append(f"{name}|" + "-".join(vals))
        return "\\n".join(rows)
