class Recorder:
    """Record the same parent/child calls used by the SDK."""

    def __init__(self, **fields):
        self.fields = fields
        self.children = []
        self.ended = False

    def start_observation(self, **fields):
        child = Recorder(**fields)
        self.children.append(child)
        return child

    def update(self, **fields):
        self.fields.update(fields)

    def end(self):
        self.ended = True

    def flush(self):
        self.flushed = True
