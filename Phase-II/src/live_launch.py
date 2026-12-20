from live_sweep import *
if __name__=='__main__':
    submit(design_cm(),int(os.environ.get('APEX_JOBS','16')),False)