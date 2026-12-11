import json, random

# Show only one kind of error: "inline", "code_block", or None for all
SOURCE = "inline"

recs = {r["id"]: r for r in map(json.loads, open("so_records.jsonl", encoding="utf-8"))}

pairs = [(r, recs[o]) for r in recs.values()
         if r["role"] == "duplicate" and r["error_text"]
         and (SOURCE is None or r["text_source"] == SOURCE)
         for o in r["duplicate_of"] if o in recs and recs[o]["error_text"]]

print(f"{len(pairs)} pairs found, showing 10 random ones")

for dup, orig in random.sample(pairs, min(10, len(pairs))):
    print("=" * 80)
    print("DUPLICATE:", dup["title"], dup["link"])
    print(dup["error_text"][:500])
    print("-" * 80)
    print("ORIGINAL: ", orig["title"], orig["link"])
    print(orig["error_text"][:500])