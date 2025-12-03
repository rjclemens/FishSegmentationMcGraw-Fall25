import sys

input_file = sys.argv[1]
with open(f'{input_file}') as src, open(f'{input_file}.csv', 'w') as dst:
    dst.write("filename,severity\n")
    for line in src:
        if ':' in line:
            name, val = line.strip().split(': ')
            dst.write(f"{name},{val}\n")