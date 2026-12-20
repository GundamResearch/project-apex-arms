from ledger_stress import run,BH
from ledger_summary import score
ALTERNATE=BH/'alternative'
if __name__=='__main__':
    run(1.,ALTERNATE)
    score(ALTERNATE)