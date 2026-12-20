from cue_screen import *
if __name__=='__main__':
    for a,b in [(30,74.25),(30,74.50),(30,74.75),(67,80),(67.5,80),(68,80),(68.25,80),(68.5,80),(69,80)]:
        if not (JG/('Q'+str(a)+'_'+str(b)+'.csv')).exists():grid(a,b)
