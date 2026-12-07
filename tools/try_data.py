import time

from musika.data import load_chorales

start = time.time()
chorales, excluded = load_chorales()
print("Chorales kept:", len(chorales))
print("Excluded:     ", len(excluded))
print("First chorale:", chorales[0].id, [part.partName for part in chorales[0].parts])
print("Time:          %.0f seconds" % (time.time() - start))