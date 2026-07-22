f = open('tmp_test.txt', encoding='utf-8', errors='replace')
lines = f.readlines()
print(''.join(lines[-25:]))
