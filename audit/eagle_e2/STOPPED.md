# Gate E2 stopped

No automatic restart or parameter change.

```
Traceback (most recent call last):
  File "/Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/audit/eagle_e2/suite.py", line 21, in <module>
    for b in [0,300,500]:run('readout.py','E1b',seed,b)
                         ~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/audit/eagle_e2/suite.py", line 12, in run
    print('RUN',cmd,flush=True);subprocess.run(cmd,cwd=ROOT,check=True)
                                ~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/Library/Frameworks/Python.framework/Versions/3.14/lib/python3.14/subprocess.py", line 577, in run
    raise CalledProcessError(retcode, process.args,
                             output=stdout, stderr=stderr)
subprocess.CalledProcessError: Command '['/Library/Frameworks/Python.framework/Versions/3.14/bin/python3', '-B', '/Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/audit/eagle_e2/readout.py', 'E1b', '0', '0']' returned non-zero exit status 1.

```
