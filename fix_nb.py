# Check notebook JSON at position 10135
with open('PhanTich_PhanBoXacSuat_DaHoiQuy.ipynb', 'r', encoding='utf-8') as f:
    s = f.read()

start = max(0, 10135 - 50)
snippet = s[start:10135 + 50]
# Write to file to avoid console encoding
with open('snippet.txt', 'w', encoding='utf-8') as out:
    out.write(repr(snippet))

# Try to parse JSON
import json
try:
    json.load(open('PhanTich_PhanBoXacSuat_DaHoiQuy.ipynb', 'r', encoding='utf-8'))
    print('JSON OK')
except json.JSONDecodeError as e:
    print('Error:', e.msg, 'at', e.pos, 'line', e.lineno, 'col', e.colno)
