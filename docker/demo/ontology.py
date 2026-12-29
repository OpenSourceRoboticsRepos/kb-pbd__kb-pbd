"""Parses the released ontologies and classifies actions with HermiT and Pellet (through owlready2)."""
import numpy as np
import owlready2
from common import OUT, REPO, save_json, write_csv
from rdflib import OWL, RDF, RDFS, BNode, Graph, Namespace, URIRef
from rdflib.collection import Collection

HA = Namespace("http://www.fortiss.org/ont/human-action#")
CORE = Namespace("http://www.fortiss.org/ont/robotics/core#")
OBJ = Namespace("http://www.fortiss.org/ont/robotics/object#")
SEQ = Namespace("http://www.fortiss.org/ont/robotics/seq#")
PCC = Namespace("http://www.fortiss.org/ont/empress/process-controlcabinet#")
EX = Namespace("http://example.org/replication#")
IN_SECOND = URIRef("http://www.w3.org/2006/timeinSecond")  # as written in the result file (prefix without '#')

print("\n== D. ontologies ==")
parse = {}
for name in ("human-action.ttl", "programming-by-demonstration-result.ttl"):
    try:
        parse[name] = f"ok, {len(Graph().parse(REPO / 'ontologies' / name, format='turtle'))} triples"
    except Exception as err:  # rdflib raises its own BadSyntax type
        parse[name] = "FAILS: " + " ".join(str(err).split())[:140]
    print(f"{name}: {parse[name]}")
c3 = all(v.startswith("ok") for v in parse.values())

text = (REPO / "ontologies" / "human-action.ttl").read_text(encoding="utf-8")
tbox = Graph().parse(data="@prefix dc: <http://purl.org/dc/elements/1.1/> .\n" + text, format="turtle")
result = Graph().parse(REPO / "ontologies" / "programming-by-demonstration-result.ttl", format="turtle")
print("human-action.ttl with the missing dc: prefix:", len(tbox), "triples")

# --- example process, read from the result file
chain, node = [], result.value(HA["1716"], HA.hasNext)
print("1716 hasNext", node.split("#")[1], "| startsWith", result.value(node, HA.startsWith).split("#")[1],
      "| EndsWith", result.value(node, HA.EndsWith).split("#")[1])
action, end = node, result.value(node, HA.EndsWith)
node = result.value(node, HA.startsWith)
stamps = []
while node is not None:
    chain.append(node)
    for prop in (HA.performedAtTime, HA.hasStartTime, HA.hasEndTime):
        stamp = result.value(node, prop)
        if stamp is not None:
            stamps.append(float(result.value(stamp, IN_SECOND)))
            print(f"  {node.split('#')[1]:10s} {prop.split('#')[1]:16s} {stamps[-1]:.4f}")
    node = result.value(node, HA.hasNext)
order_ok = chain[-1] == end and stamps == sorted(stamps)
print("chain ends at EndsWith and time stamps increase:", order_ok)


def matrix(name):
    v = [float(result.value(HA[name], SEQ[f"_dp_{i}"])) for i in range(1, 13)]
    return np.array(v).reshape(3, 4)


release = matrix("Release-1-HandPose-Tranform")
offset = float(result.value(HA["Hand-Rail-Lateral-Offset"], SEQ["_dp_4"]))
target = matrix("1716-robot-process-InsertTerminalBlockTask-1-TargetFrameJointTransform")
print(f"release pose x {release[0, 3]:.5f} - offset {offset} = {release[0, 3] - offset:.5f}; robot target x {target[0, 3]:.5f};"
      f" det R {np.linalg.det(release[:, :3]):.6f}")

# --- reasoner input
undeclared = [CORE.Part, OBJ.TerminalBlock, OBJ.TopHatRail]
base = Graph()
for t in tbox:
    base.add(t)
for t in result:
    if not (t[1] == RDF.type and isinstance(t[2], BNode) and (t[2], None, None) not in result):
        base.add(t)
dropped = len(tbox) + len(result) - len(base)
for s in list(base.subjects(RDF.type, OWL.Ontology)):
    base.remove((s, None, None))
for c in undeclared:
    print("  added:", c.split("/")[-1], "a owl:Class", "(already used)" if (None, None, c) in base else "")
    base.add((c, RDF.type, OWL.Class))
print(f"left out: owl:imports (three addresses give 404), {dropped} triples (types that point to undefined blank nodes, or duplicates)")


def define(g, name, picks=None, places=None, grasp=None):
    """Defined class in the style of InsertTerminalBlock."""
    members = [HA.PickAndPlace]
    for prop, key, filler in ((HA.hasPickObject, OWL.someValuesFrom, picks), (HA.hasPlaceObject, OWL.someValuesFrom, places),
                              (HA.hasGraspType, OWL.hasValue, grasp)):
        if filler is not None:
            r = BNode()
            g.add((r, RDF.type, OWL.Restriction))
            g.add((r, OWL.onProperty, prop))
            g.add((r, key, filler))
            members.append(r)
            if key == OWL.someValuesFrom:
                g.add((filler, RDF.type, OWL.Class))
                g.add((filler, RDFS.subClassOf, CORE.Part))
    both, items = BNode(), BNode()
    Collection(g, items, members)
    g.add((both, RDF.type, OWL.Class))
    g.add((both, OWL.intersectionOf, items))
    g.add((EX[name], RDF.type, OWL.Class))
    g.add((EX[name], OWL.equivalentClass, both))


def act(g, name, pick=None, place=None, grasp=None, kind=HA.PickAndPlace):
    g.add((EX[name], RDF.type, OWL.NamedIndividual))
    g.add((EX[name], RDF.type, kind))
    for prop, cls in ((HA.hasPickObject, pick), (HA.hasPlaceObject, place)):
        if cls is not None:
            thing = EX[f"{name}-{prop.split('#')[1]}"]
            g.add((thing, RDF.type, OWL.NamedIndividual))
            g.add((thing, RDF.type, cls))
            g.add((EX[name], prop, thing))
    if grasp is not None:
        g.add((EX[name], HA.hasGraspType, grasp))


# World 1: released files only (plus declarations). World 2: with type facts, further cases and everyday actions.
bare, full = Graph(), Graph()
for t in base:
    bare.add(t)
    full.add(t)
facts = [(PCC["FeedThroughTerminalBlockPt10-1"], OBJ.TerminalBlock), (PCC["TopHatRail-1"], OBJ.TopHatRail)]
for s, c in facts:
    print("  type fact for the sample:", s.split("#")[1], "a", c.split("/")[-1])
    full.add((s, RDF.type, OWL.NamedIndividual))
    full.add((s, RDF.type, c))
act(full, "wrong-place", OBJ.TerminalBlock, CORE.Part)
act(full, "wrong-pick", CORE.Part, OBJ.TopHatRail)
act(full, "missing-pick", None, OBJ.TopHatRail)
act(full, "missing-place", OBJ.TerminalBlock, None)
act(full, "not-pick-and-place", OBJ.TerminalBlock, OBJ.TopHatRail, kind=HA.CompositeAction)
act(full, "screwdriver", OBJ.ScrewDriver, CORE.Part)
act(full, "core-screwdriver", CORE.ScrewDriver, CORE.Part)
act(full, "other-tool", OBJ.Tool, CORE.Part)
full.add((HA.AdductedThumb, RDF.type, OWL.NamedIndividual))
full.add((HA.AdductedThumb, RDF.type, HA.GraspType))
define(full, "PutTeabag", EX.Teabag, EX.Mug)
define(full, "CloseMilk", EX.MilkLid, EX.MilkBottle)
define(full, "SqueezeSponge", EX.Sponge, None, HA.SmallDiameter)
define(full, "ScratchSponge", EX.Sponge, None, HA.AdductedThumb)
act(full, "a-put-teabag", EX.Teabag, EX.Mug)
act(full, "a-close-milk", EX.MilkLid, EX.MilkBottle)
act(full, "a-squeeze-sponge", EX.Sponge, None, HA.SmallDiameter)
act(full, "a-scratch-sponge", EX.Sponge, None, HA.AdductedThumb)
act(full, "a-teabag-in-bottle", EX.Teabag, EX.MilkBottle)
act(full, "a-sponge-tripod", EX.Sponge, None, HA.Tripod)
# World 3: the wrong label is asserted. Is it refused (inconsistent)?
wrong = Graph()
for t in full:
    wrong.add(t)
wrong.add((EX["wrong-place"], RDF.type, HA.InsertTerminalBlock))


def reason(graph, name, engine):
    path = OUT / f"reasoner_input_{name}.nt"
    graph.add((URIRef("http://example.org/replication"), RDF.type, OWL.Ontology))
    graph.serialize(path, format="nt", encoding="utf-8")
    world = owlready2.World()
    onto = world.get_ontology(path.as_uri()).load()
    run = {"HermiT": owlready2.sync_reasoner_hermit, "Pellet": owlready2.sync_reasoner_pellet}[engine]
    try:
        with onto:
            run(world, infer_property_values=True, debug=0)
    except owlready2.OwlReadyInconsistentOntologyError:
        return None
    return world


def types(world, iri):
    found = set()
    for c in world[str(iri)].is_a:
        if isinstance(c, owlready2.ThingClass):
            found |= {a.iri for a in c.ancestors()}
    return {i.split("#")[-1] for i in found if "fortiss" in i or "example.org" in i}


DEFINED = {"InsertTerminalBlock", "UseTool", "ScrewTightening", "PutTeabag", "CloseMilk", "SqueezeSponge", "ScratchSponge"}
ITB, SCREW = {"InsertTerminalBlock"}, {"UseTool", "ScrewTightening"}
cases = [
    ("bare", HA["test-pap"], "authors' test individual, released facts only", ITB),
    ("bare", action, "sample action, released facts only (object types missing)", set()),
    ("full", action, "sample action + 2 type facts", ITB),
    ("full", EX["wrong-place"], "terminal block placed on another part", set()),
    ("full", EX["wrong-pick"], "another part placed on the rail", set()),
    ("full", EX["missing-pick"], "no pick object", set()),
    ("full", EX["missing-place"], "no place object", set()),
    ("full", EX["not-pick-and-place"], "right objects, only CompositeAction", set()),
    ("full", EX["screwdriver"], "pick object:ScrewDriver", SCREW),
    ("full", EX["core-screwdriver"], "pick core:ScrewDriver (second class of that name)", None),
    ("full", EX["other-tool"], "pick another object:Tool", {"UseTool"}),
    ("full", EX["a-put-teabag"], "Table III PutTeabag", {"PutTeabag"}),
    ("full", EX["a-close-milk"], "Table III CloseMilk", {"CloseMilk"}),
    ("full", EX["a-squeeze-sponge"], "Table III SqueezeSponge", {"SqueezeSponge"}),
    ("full", EX["a-scratch-sponge"], "Table III ScratchSponge", {"ScratchSponge"}),
    ("full", EX["a-teabag-in-bottle"], "teabag into the milk bottle", set()),
    ("full", EX["a-sponge-tripod"], "sponge with Tripod grasp", set()),
]
rows, ok, facts_out = [], {}, {}
for engine in ("HermiT", "Pellet"):
    worlds = {"bare": reason(bare, "bare", engine), "full": reason(full, "full", engine)}
    print(f"\n[{engine}] consistent:", {n: w is not None for n, w in worlds.items()})
    for w, iri, what, expected in cases:
        if worlds[w] is None:
            ok[engine, str(iri), w] = False
            continue
        every = types(worlds[w], iri)
        got = every & DEFINED
        verdict = "info" if expected is None else "ok" if got == expected else "WRONG"
        ok[engine, str(iri), w] = verdict != "WRONG"
        rows.append([engine, w, str(iri), what, " ".join(sorted(got)), "-" if expected is None else " ".join(sorted(expected)), verdict, " ".join(sorted(every))])
        print(f"  {verdict:5s} {what:58s} -> {', '.join(sorted(got)) or 'none of the defined classes'}")
    if worlds["full"] is not None:
        caps = sorted(c.name for c in getattr(worlds["full"][str(action)], "performsCapability", []))
        prim = "PrimitiveAction" in types(worlds["full"], EX["a-squeeze-sponge"])
        print("  inferred performsCapability of the sample:", caps)
        print("  SqueezeSponge action also becomes a PrimitiveAction (domain of hasGraspType):", prim)
        facts_out[engine] = {"capabilities": caps, "squeeze_is_primitive": prim}
    refused = reason(wrong, "wrong_label", engine) is None
    facts_out.setdefault(engine, {})["wrong_label_refused"] = refused
    print("  wrong InsertTerminalBlock label asserted for the wrong place object is refused:", refused)
write_csv("reasoner_classes.csv", ["reasoner", "facts", "individual", "case", "defined_classes", "expected", "verdict", "all_classes"], rows)
c2 = all(ok.values())
save_json("ontology.json", {"parse": parse, "order_ok": order_ok, "stamps": stamps, "other": facts_out,
                            "C2": {"pass": c2}, "C3": {"pass": c3}})
