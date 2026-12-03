def load(name):
    """The environment module (prompts, demonstrations, episode helpers) of 'alfworld' or 'webarena'."""
    if name == 'alfworld':
        from . import alfworld
        return alfworld
    if name == 'webarena':
        from . import webarena
        return webarena
    raise ValueError(name)
