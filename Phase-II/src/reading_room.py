"""Compile the reviewed bilingual reading notes to accessible static HTML. Local text only."""
from io_apex import *
import html,re,sys
def escape(s):return html.escape(s,quote=True)
def link(url,name):
    out=' target="_blank" rel="noopener noreferrer"' if url.startswith(('http:','https:')) else ''
    assert not re.match(r'(?i)^(javascript:|data:|file:)',url)
    return f'<a href="{escape(url)}"{out}>{escape(name)}</a>'
def inline(s):
    def insert(m):
        if m.group(1):return link(m.group(2),m.group(1))
        if m.group(3):return '<strong>'+escape(m.group(3))+'</strong>'
        return '<code>'+escape(m.group(4))+'</code>'
    t='';base=0
    for x in re.finditer(r'\[([^]]+)\]\(([^)]+)\)|\*\*([^*]+?)\*\*|`([^`]+)`',s):
        t+=escape(s[base:x.start()])+insert(x);base=x.end()
    return t+escape(s[base:])
def table(rows):
    rows=[[s.strip() for s in r.strip('|').split('|')] for r in rows]
    assert len(rows)>1 and all(len(r)==len(rows[0]) for r in rows),rows
    assert all(re.fullmatch(':?-+:?',k) for k in rows[1])
    flags=[' class="num"' if x.endswith(':') else '' for x in rows[1]]
    def tr(row,tag):
        t=' scope="col"' if tag=='th' else ''
        return '<tr>'+''.join('<'+tag+t+fl+'>'+inline(x)+'</'+tag+'>' for x,fl in zip(row,flags))+'</tr>'
    return '<div tabindex="0" class="table"><table><thead>'+tr(rows[0],'th')+'</thead><tbody>'+''.join(tr(r,'td') for r in rows[2:])+'</tbody></table></div>'
def media(src,alt='',short=''):
    if src.endswith('.mp4'):v='<video preload="metadata" playsinline controls poster="../media/cover.png" src="'+escape(src)+'" aria-label="'+escape(alt)+'"></video>'
    else:v='<a href="'+escape(src)+'"><img loading="lazy" alt="'+escape(alt)+'" src="'+escape(src)+'"></a>'
    return '<figure>'+v+('<figcaption>'+inline(short)+'</figcaption>' if short else '')+'</figure>'
def render(src,stem,lang,section,local=False):
    cn=lang=='zh-CN'
    fs=ROOT/src
    target=(ROOT if local else ROOT/'guide')/(stem+'.html')
    lines=fs.read_text(encoding='utf-8-sig').splitlines();assert lines.pop(0).startswith('# ')
    title=fs.read_text(encoding='utf-8-sig').splitlines()[0][2:]
    up='' if local else '../'
    prefix='guide/' if local else ''
    portal=up+('启动%20PROJECT%20APEX.html' if cn else 'index.html')
    pdf=up+'output/pdf/'+('00_Directions_CN' if cn else '00_Directions_EN')+'.pdf'
    def a(c,z):return z if cn else c
    nav=[(a('Results','情景对照'),portal+'#directions/332'),(a('Read PDF','八页图谱'),pdf),(a('Papers & checks','论文与复现'),portal+'#papers'),(a('Media','发布材料'),portal+'#media')]
    links=''.join(link(h,v) for v,h in nav)
    toc=[];body=[];idx=0;fig=0
    while idx<len(lines):
        line=lines[idx].strip()
        idx+=1
        if not line:continue
        if line.startswith(('~~~','```')):
            pre=[];sep=line[:3]
            while idx<len(lines) and not lines[idx].startswith(sep):pre.append(lines[idx]);idx+=1
            assert idx<len(lines)
            body.append('<pre><code>'+escape('\n'.join(pre))+'</code></pre>');idx+=1
        elif line.startswith('## '):
            name=line[3:];anchor='s'+str(len(toc)+1)
            toc.append((anchor,name))
            body.append(f'<h2 id="{anchor}">'+inline(name)+'</h2>')
        elif line.startswith('### '):body.append('<h3>'+inline(line[4:])+'</h3>')
        elif line.startswith('|'):
            rows=[line]
            while idx<len(lines) and lines[idx].strip().startswith('|'):rows.append(lines[idx]);idx+=1
            body.append(table(rows))
        elif line.startswith('- ') or re.match(r'[0-9]+\. ',line):
            tag='ul' if line.startswith('- ') else 'ol'
            rx=r'^- ' if tag=='ul' else r'^[0-9]+\. '
            rows=[line]
            while idx<len(lines) and re.match(rx,lines[idx].strip()):rows.append(lines[idx].strip());idx+=1
            body.append('<'+tag+'>'+''.join('<li>'+inline(re.sub(rx,'',r))+'</li>' for r in rows)+'</'+tag+'>')
        elif line.startswith('> '):body.append('<blockquote><span>'+inline(line[2:])+'</span></blockquote>')
        else:
            if stem=='social' and (m:=re.match(r'\[.+?\]\((\.\./media/[^)]+)\)',line)):
                alts=[s.split('**')[-1].strip() for s in lines[idx:idx+3] if s.startswith('**English alt text**')]
                body.append(media(m.group(1),alts[0] if alts else 'PROJECT APEX '+m.group(1).split('/')[-1]))
            body.append('<p>'+inline(line)+'</p>')
            if not fig and (stem in ('summary','brief') or (local and stem.startswith('给'))):
                fig=1
                body.append(media(up+'media/Arms.png',a('Arm length relative to the ancestral body and in absolute terms across resource settings','不同条件下的相对臂长与绝对臂长'),
                    a('Ancestral reference = 1. The same animal can grow longer arms while becoming relatively shorter-armed.','祖先基准为 1。身体增大的速度如果更快，手臂就可能绝对变长、相对变短。')))
    navs=''.join(link('#'+k,v) for k,v in toc)
    side=a('On this page','本页目录') if len(toc)>1 else a('Project files','快速入口')
    extra=a('Counterfactual simulations · AI-assisted research draft · Awaiting independent review','反事实模拟研究　·　生成式人工智能参与　·　未经同行评审')
    captions='<link rel="stylesheet" href="captions.css"><script defer src="cues.js"></script><script defer src="captions.js"></script>' if stem=='social' else ''
    page=f"""<!DOCTYPE html>
<html lang="{lang}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="theme-color" content="#0b1c25"><title>{escape(title)} · PROJECT APEX</title>
<link rel="icon" href="data:,"><link rel="stylesheet" href="{prefix}reader.css"><script defer src="{prefix}reader.js"></script>{captions}</head>
<body id="top"><header><div class="bar"><a href="{portal}" class="brand">PROJECT <b>APEX</b><sup>II</sup></a><nav class="links">{links}</nav></div></header>
<main><aside><strong>{side}</strong>{navs if len(toc)>1 else links}</aside>
<article><div class="label">{escape(section)}　 /　 {a('20 Dec 2026','2026 年 12 月 20 日')}</div><h1>{escape(title)}</h1>
{chr(10).join(body)}</article></main><footer><span>{extra}</span>{link('#top',a('Back to top ↑','回到顶部 ↑'))}</footer></body></html>
"""
    target.write_text(page,encoding='utf8')
    print(target.name,len(page),len(toc),page.count('<figure>'))
def build():
    for doc,name,lang,caption in [
        ('docs/Brief.md','brief','en','Research brief'),('docs/Summary.md','summary','zh-CN','中文摘要'),
        ('docs/Social.md','social','zh-CN','X 发布草案'),('docs/Editorial.md','editor','en','Editorial notes'),
        ('硬件性能报告.md','hardware','zh-CN','硬件性能与计时'),('docs/Methods.md','methods','en','Research index · 复现说明'),
        ('media/CREDITS.md','credits','en','Visual sources')]:
        render(doc,name,lang,caption)
    render('docs/Release_CN.md','验收说明','zh-CN','离线审阅',False)
    for draft in ROOT.glob('给*.md'):
        if (ROOT/'验收说明.md').exists() or (ROOT.parent/'APEX-work').is_dir():render(draft.name,draft.stem,'zh-CN','研究简报',True)
    if (ROOT/'验收说明.md').is_file():render('验收说明.md','验收说明','zh-CN','本机交付',True)
if __name__=='__main__':build()
