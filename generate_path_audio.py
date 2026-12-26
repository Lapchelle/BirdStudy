import csv

with open('manifest_fragments.csv', 'r', encoding='utf-8') as f:
    rows = list(csv.reader(f))

header = rows[0]
if 'audio' in header:
    audio_idx = header.index('audio')
else:
    audio_idx = len(header)
    header.append('audio')
    for row in rows[1:]:
        row.append('')

for row in rows[1:]:
    fragment_id = row[0]  # fragment_id в первом столбце
    row[audio_idx] = f'/data/local-files/?d=BirdVoicesTotal/{fragment_id}'

with open('manifest_fragments.csv', 'w', encoding='utf-8', newline='') as f:
    writer = csv.writer(f)
    writer.writerows(rows)

print("Готово")