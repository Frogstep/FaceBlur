"""The exception a job raises when the user cancels it. Kept in its own module
so the light tools (VideoCut) can use the GUI workers without loading the face
models."""


class Cancelled(Exception):
    pass
