"""Read the shipped subtitles. Use a local, separate caption area on file:// pages."""
from io_apex import *
import re
def parse(name):
    src=(ROOT/'media'/('After_the_boundary.'+name+'.srt')).read_text(encoding='utf8').strip()
    def t(code):
        h,m,s,ms=map(int,re.split('[:,]',code))
        return h*3600+m*60+s+ms/1000.
    data=[]
    for i,block in enumerate(src.split('\n\n')):
        k,row,*p=block.splitlines()
        lo,hi=map(t,row.split(' --> '))
        assert int(k)==i+1 and (lo==data[-1][1] if data else lo==0.) and hi>lo
        data.append([lo,hi,'\n'.join(p)])
    assert len(data)==13 and data[-1][1]==52.
    return data
if __name__=='__main__':
    d=dict(en=parse('en'),zh=parse('zh-Hans'))
    assert [x[:2] for x in d['en']]==[x[:2] for x in d['zh']]
    (ROOT/'guide/cues.js').write_text("window.APEX_CAPTIONS="+json.dumps(d,ensure_ascii=False,separators=(',',':'))+";\n",encoding='utf8')
