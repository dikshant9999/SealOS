from core.brain import Brain

brain = Brain()

print("=" * 40)
print("SealOS v0.2")
print("=" * 40)

while True:

    message = input("\nYou: ")

    if message.lower() == "exit":
        break

    reply = brain.chat(message)

    print(f"\nSeal: {reply}")