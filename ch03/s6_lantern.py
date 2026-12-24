import lantern
from lantern import data, show

print("lantern", lantern.__version__)
sets = {"tickets": data.tickets, "entities": data.ticket_entities,
        "passages": data.passages, "qa": data.qa,
        "chats": data.chats, "preferences": data.preferences,
        "tool_calls": data.tool_calls,
        "voice_notes": data.voice_notes, "photos": data.photos}
show.say(", ".join(f"{name} {len(load()):,}"
                   for name, load in sets.items()))
print("tickets:", {s: len(data.tickets(s)) for s in data.SPLITS})
show.say("intents: " + ", ".join(data.LABELS))
