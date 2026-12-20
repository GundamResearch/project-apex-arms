"""Build the paired public drafts from fixed, short English copy. Nothing is posted."""
from io_apex import *
import re
THREAD=[
('If T. rex had survived, would its descendants have grown longer arms? In 36 of 72 simulated settings, yes. Adjust for body size, and all 72 averages went the other way. A counterfactual study built with OpenAI Codex. Research draft, not peer reviewed.',
 '如果霸王龙活了下来，后代的手臂会变长吗？72 组模拟条件中，有 36 组的平均绝对臂长增加。校正体型后，72 组的均值都朝相反方向变化。这是借助 OpenAI Codex 完成的反事实研究，尚未经同行评审。',
 'After_the_boundary.mp4','用 52 秒英文短片开场。首条不点名个人，先让读者看到问题和数字。',
 'A reconstructed tyrannosaur, a supported 60 kg load test, simulated arm lengths and the cost of a learning rule. The load is hypothetical.'),
('A bigger descendant can have longer arms and still be relatively short-armed. In one setting, mean absolute length rose 10.6% while size-adjusted length fell 7.6%. The two measures answer different questions.',
 '身体变大后，手臂可以更长，同时显得更短。一个情景里，平均绝对臂长增加了 10.6%，校正体型后却下降了 7.6%。这两种量回答不同的问题。',
 'Arms.png','原图保留三种资源条件和祖先基准。对应图谱第 1、2 页。',
 'Each dot represents one setting. Absolute mean arm length rose in 24 usual, 12 scarce and zero delayed settings out of 24 each. All 72 adjusted means fell.'),
('The surprise came when we switched arm contact on. All 12 coevolving settings gave relatively shorter arms than with contact blocked. Same number of histories with offspring on each side: 1,493 of 1,536. But 36 histories changed fate.',
 '意外出现在打开前肢接触之后。12 组共同演化条件下，开启接触时的相对臂长配对均值都更低。两边恰好各有 1,493 条历史留下后代，分母都是 1,536。却有 36 条历史改变了命运。',
 'Contact.png','图中是配对均值和未经多重校正的误差线。下一条紧跟限定。',
 'Contact on minus off. All 12 differences in relative length are negative, with some error bars crossing zero. Among 1,475 comparable pairs the equal-setting mean difference is minus 0.060 ancestral units.'),
('Contact added force, work and injury risk to both predators. We can’t isolate the cause. Elsewhere, one of 128 runs in a single setting crossed all three cutoffs for relative length, muscle area and grip.',
 '打开接触会同时增加两种捕食者的抓持力、做功和受伤风险。还无法区分哪一项主导了结果。在另一组条件里，128 条历史中恰有一条同时达到相对臂长、肌肉截面积和抓持的强化门槛。',
 'Exception.png','使用第 587 号情景的四个成体和一条消失记录。001 等标签只在档案中使用，不作为物种名称。',
 'Four adults from the same setting. In run 61, 121 of 207 adults crossed all three cutoffs. Two of 128 histories lost this lineage by the end.'),
('Could learning pay for itself? In a separate food contest, a costly updating rule raised persistence by 6.26 percentage points. In a stress test with random routes it lowered persistence by 10.94 points. Each cohort started with blank memories.',
 '学习能回本吗？在另一项护食试验中，有成本的经验更新机制让延续率提高了 6.26 个百分点。在路线随机的一项压力测试里，却下降了 10.94 个百分点。每批个体都从空白记忆开始。',
 'Learning.png','别把这组对照换算成智商。两项估计的比较族不同。',
 'Active learning compared with silent expression of the learning system. The main contest used 16,384 paired histories. The random-route stress test used 512.'),
('Here are three adults from the saved simulations. The orange parts are their arms. Look at the middle one, then at its population mean. I wanted to show a real model state, even where it makes a poor mascot for the average.',
 '这是从模拟记录中找回的三个个体。橙色部分是前肢。看看中间那只，再看它所在情景的均值。我希望保留真实的模拟状态，即使它很难代表平均水平。',
 'Outcomes.png','橙色节段对应前肢。椭球表示质量与惯量，并非皮肤或骨骼外形。',
 'Three rendered segment models from different food rules. In the scarce setting the illustrated adult has 2.09 times the reference relative arm length, but the setting mean is only 0.971.'),
('I used Codex to build the simulations, look for counterexamples and package the checks. The first question I’d like a reviewer to ask is whether the assumed costs of contact are defensible. @thsottiaux @OpenAIDevs',
 '我用 Codex 建立模拟、寻找反例、打包复算材料。我最希望审稿人先问，模型给前肢接触设定的代价是否站得住脚。@thsottiaux @OpenAIDevs',
 'cover.png','收尾只在这一条提及两个账号。待有可公开访问的资料地址后，可在此加一个链接。不要填写本地路径。',
 'A modified digital skeleton based on BHI 3033. The arms are inferred in the reconstruction. The model tests conditional mechanisms.')]
SIDES=[
('The same pair of teeth clears 65 MPa when each tooth gets the full jaw moment on its own. With one shared moment, the best common pressure is 39.42 MPa. A static calculation for two positions on BHI 3033, 25 mm from each tip.',
 '同一对牙齿，单独使用全部闭颌力矩时各自都能超过 65 MPa。两者共用一个力矩时，能同时达到的最高压力只有 39.42 MPa。这是 BHI 3033 两个位置在距齿尖 25 毫米处的静力算例。',
 'Torque.png','另日单独发布。03 号研究在 56 对中的全局最高值是 49.34 MPa，图中选定牙对是 39.42 MPa。',
 'Upper right teeth 4 and 5 on BHI 3033 reach 71.53 and 87.82 MPa separately. The best common value is 39.42 MPa under a fixed closing moment.'),
('I ran the same 4,096 simulated histories in two precisions. FP64 lost the lineage 412 times. FP32 lost it 415 times. The totals differ by three. Compare the runs one by one, and 109 outcomes changed.',
 '把双精度换成单精度后，4,096 条历史的灭绝总数只差 3 条。逐条核对时，结局发生改变的有 109 条。只对比汇总数字会漏掉这一点。',
 'Precision.png','适合单独给技术读者。可仅在本条末尾加 @OpenAIDevs，若主串已标注则免。',
 'The same 4,096 keys were evaluated in FP64 and FP32. A small change in aggregate loss masked changes in which histories were lost.')]
def main():
    import csv
    items=THREAD+SIDES
    bits=[];meta=[]
    for i,(e,zh,media,note,alt) in enumerate(items,1):
        en=e.replace('Same number of histories with offspring on each side: 1,493 of 1,536.','Both treatments retained 1,493 of 1,536 histories.')
        en=en.replace('Research draft, not peer reviewed.','Unreviewed research draft.').replace('more muscle and greater grip','more relative muscle area and greater grip').replace('at its population mean','at its setting mean')
        note=note.replace('001 等标签','P061 等标签')
        assert len(en)<=260,(i,len(en))
        status='主串 '+str(i)+'/7' if i<=7 else '独立选题 '+str(i-7)
        link='../media/'+media
        bits.append(f'## {status}\n\n> {en}\n\n{zh}\n\n[{media}]({link})　{note}\n\n**English alt text**　{alt}')
        meta.append(dict(number=i,format='thread' if i<=7 else 'standalone',english=en,characters=len(en),chinese=zh,asset=media,alt=alt,direction=note))
    head="""# If T. rex had survived…

推荐用一条七帖的英文串，先放片，随后给出可以核对的分母和一个反例。附两条可另日使用的独立文案。英文块可直接复制。每条正文不超过 260 个 Unicode 字符，未附任何占位地址。平台计数以编辑器为准。所有材料均未发布。

## 账号和发布顺序

- Tibo 是 [Thibault Sottiaux](https://forum.openai.com/en/public/events/codex-is-for-everyone-why-codex-matters-beyond-code-fa40puy7wi)，其公开账号为 [@thsottiaux](https://x.com/thsottiaux/with_replies)。直接找 Codex 的开发者渠道可用 [@OpenAIDevs](https://developers.openai.com/blog/intro)。建议只在收尾提及，避免逐条打扰。
- 若另发一条介绍项目来历的短帖，可只提及 [@OpenAI](https://x.com/OpenAI)。不暗示合作、赞助、认可或发现优先权。选择一个公开版本的可复核资料链接即可。当前只交付本地文件。
- 英文推文使用项目发起者第一人称。正式发送前，应当确认这些表述符合本人经历。视频为英文画面、无配音，另有中英文字幕。发布图片时可使用各条末尾的替代文字。
"""
    tail="""## 图源与透明度

骨架改编自 [Sellers 等，2017](https://doi.org/10.7717/peerj.3420) 与其[数字重建](https://doi.org/10.6084/m9.figshare.4700275.v1)，已重设姿势、镜像前肢并加入测试装置。牙齿面积与压力来自 [Gignac 与 Erickson，2017](https://doi.org/10.1038/s41598-017-02161-w) 的附表复算。两项素材均按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 署名。若重新裁剪，保留署名与改编说明。其他图为模拟数据的可视化。

可放在公开页面的说明为以下英文段落。

> This is a computational thought experiment. OpenAI Codex assisted with research, implementation, analysis, visuals and writing. The project has no implied affiliation with OpenAI. The results await independent review.

最近核对账号与链接的日期为 2026 年 12 月 20 日。"""
    (ROOT/'docs/Social.md').write_text(head+'\n'+'\n\n'.join(bits)+'\n\n'+tail+'\n',encoding='utf-8')
    (ROOT/'media/X_English.txt').write_text('\n\n'.join(x['english'] for x in meta[:7])+'\n',encoding='utf8')
    dump(ROOT/'media/X_bilingual.csv',meta)
    print('characters',[(x['number'],x['characters']) for x in meta])
if __name__=='__main__':main()