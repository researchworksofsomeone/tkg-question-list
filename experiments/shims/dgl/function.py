class _Sum:
    def __init__(self, msg, out):
        self.msg, self.out = msg, out


def sum(msg, out):  # noqa: A001
    return _Sum(msg, out)
