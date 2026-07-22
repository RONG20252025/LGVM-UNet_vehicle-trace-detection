import subprocess, time, sys

proc = subprocess.Popen(
    [r'D:\Users\12404\anaconda3\envs\torch\python.exe', 'train_segmentation.py',
     '-c', 'configs/config_unet_ct_multi_att_dsv.json'],
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    cwd=r'D:\Users\12404\Documents\Attention-Gated-Networks-master'
)

output = []
start = time.time()
while time.time() - start < 60:
    line = proc.stdout.readline()
    if not line:
        break
    line = line.decode('utf-8', errors='replace')
    output.append(line)
    print(line, end='', flush=True)
    # 如果看到第2个iter或者error就停止
    if 'epoch_iter' in line or ('1/1960' in line) or ('2/1960' in line):
        break
    if 'Error' in line or 'error' in line.lower():
        # 再读几行
        for _ in range(10):
            l2 = proc.stdout.readline().decode('utf-8', errors='replace')
            print(l2, end='')
        break

proc.terminate()
