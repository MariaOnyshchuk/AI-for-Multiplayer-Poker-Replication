import sys, glob, os, re, tomllib, collections, json
root = sys.argv[1]
rows = []
for d in sorted(os.listdir(root), key=lambda s: (int(re.match(r'\d+', s).group()), s)):
    for f in glob.glob(os.path.join(root, d, '*.phh')):
        with open(f, 'rb') as fh:
            h = tomllib.load(fh)
        rows.append(dict(dir=d, hand=h['hand'], players=h['players'],
                         start=h['starting_stacks'], fin=h['finishing_stacks'],
                         actions=h['actions'], blinds=h['blinds_or_straddles'],
                         variant=h['variant']))
json.dump(rows, open(sys.argv[2], 'w'))
print(len(rows), 'hands')
