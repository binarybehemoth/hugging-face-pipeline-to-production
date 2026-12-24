import sys

import click

from huggingface_hub.cli.hf import app


def cli_modules():
    return sum(m.startswith("huggingface_hub.cli.")
               for m in sys.modules)


def walk(group, ctx, tally):
    for name in group.list_commands(ctx):
        cmd = group.get_command(ctx, name)
        if isinstance(cmd, click.Group):
            tally["groups"] += 1
            walk(cmd, click.Context(cmd, parent=ctx), tally)
        else:
            tally["commands"] += 1
            tally["hidden"] += cmd.hidden
    return tally


print("top-level names:", len(app.list_commands(None)))
print("cli modules imported before the walk:", cli_modules())
tally = walk(app, click.Context(app),
             {"groups": 0, "commands": 0, "hidden": 0})
print("cli modules imported after the walk: ", cli_modules())
print(tally)
