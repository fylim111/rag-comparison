import json
data = json.load(open('results/logs.json'))
kg_runs = [r for r in data['runs'] if r['method'] == 'kg_rag']
print(f'KG runs logged: {len(kg_runs)}')
for r in kg_runs:
    print(f'  {r[\"query_id\"]}: {r[\"answer\"][:100]}...')