from cue_screen import *
if __name__=='__main__':
    for a,b in [(64,78),(63.5,78.5),(62,79),(63,78.5),(65,79),(65,78),(62,78)]:
        if not (JG/('Q'+str(a)+'_'+str(b)+'.csv')).exists():grid(a,b)
