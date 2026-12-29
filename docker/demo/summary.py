"""Arithmetic of the paper's tables and the final verdict."""
import json

from common import OUT

print("\n== E. arithmetic of the paper ==")
print(f"Table II: 2130 / 3029 = {213000 / 3029:.2f} %; 2130 / (3029 - 121) = {213000 / 2908:.3f} % (table 73.24, text 73.23)")
ours, base = (87.50, 90.13, 92.22), (75.60, 76.74, 90.48)
print(f"Table I means: {sum(ours) / 3:.2f} % (text: around 90 %) and {sum(base) / 3:.2f} %; gains "
      + ", ".join(f"{a - b:.2f}" for a, b in zip(ours, base)) + " points")

net = json.loads((OUT / "network.json").read_text(encoding="utf-8"))
ont = json.loads((OUT / "ontology.json").read_text(encoding="utf-8"))
word = {True: "PASS", False: "FAIL"}
c1, c2, c3 = net["C1"]["pass"], ont["C2"]["pass"], ont["C3"]["pass"]
print("\n== verdict ==")
print(f"C1 released network separates the 4 grasp types (>= 90 %): {word[c1]} ({100 * net['C1']['value']:.1f} %)")
print(f"C2 reasoner classifies the sample and rejects the negative cases: {word[c2]}")
print(f"C3 both ontology files parse as released: {word[c3]}")
print(f"[demo] output files in {OUT}")
print(f"[demo] RESULT: {word[c1 and c2 and c3]} (C1 {word[c1]}, C2 {word[c2]}, C3 {word[c3]})")
