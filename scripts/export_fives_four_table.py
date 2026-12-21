from pathlib import Path
import sys, shutil
import openpyxl as xl, csv, json
from openpyxl.styles import Alignment,Font,PatternFill,Border,Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.page import PageMargins
from openpyxl.comments import Comment
p=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve()
def read(f): return list(csv.DictReader(open(f,encoding="utf-8-sig")))
def manifest(name,count,mask='gt_mask_path'):
 a=list(map(json.loads,open('data/'+name+'.jsonl')))
 assert len(a)==len({x['image_path'] for x in a})==len({x[mask] for x in a if x[mask]})==count
 return len(a)
K=manifest('kaggle',7701,'pseudo_mask_path')
V=manifest('validation',20)
nums=[4,8,16,32,64,580]
for n in nums: manifest('train_'+str(n),n)
names={'fives':'FIVES','drive':'DRIVE','stare':'STARE-AH'}
tests={d:manifest(d+'_test',200 if d=='fives' else 20) for d in names}
raw=read('all_metrics.csv')
M=['baseline','pseudo','teacher','structure']
A={(r['dataset'],int(r['labeled_count']),r['method']):r for r in raw}
assert len(A)==len(raw)==72
S={(r['dataset'],int(r['labeled_count'] or 0),r['method']):r for r in read('stage_metrics.csv')}
assert len(S)==24
def cfg(j):return json.load(open('jobs/'+j+'/config.json'))
for (d,n,m),r in A.items():
 c=cfg(r['task_id'])
 assert c['input_samples']==n and r['mock']=='False' and tests[d]==int(r['n'])==int(r['n_dice'])
 assert max([c['kaggle_samples']]+[cfg(j)['kaggle_samples'] for j in c['job']['deps']])==(0 if m=='baseline' else K)
def label(name,num):return f'{name} · {num} 张'
def score(r):return float(r['dice'])
def rows():
 for d in names:
  for n in nums:
   yield d,n,[label('FIVES',n),label('FIVES',V),label(names[d],tests[d])],[score(A[d,n,m]) for m in M]
def font(b=False,fg='16364A',sz=11):
 return Font(name='微软雅黑',size=sz,bold=b,color=fg)
def fill(bg):return PatternFill('solid',fgColor=bg)
teal='186E75'
pp='+0.00;-0.00;0.00'
amount='#,##0" 张"'
wb=xl.Workbook()
wb.remove(wb.active)
def sheet(title,head,widths,h=40,zoom=80):
 w=wb.create_sheet(title)
 w.sheet_view.showGridLines=False
 w.sheet_view.zoomScale=zoom
 w.sheet_properties.pageSetUpPr.fitToPage=True
 w.page_setup.orientation='landscape'
 w.page_setup.paperSize=w.PAPERSIZE_A4
 w.page_setup.fitToWidth=1
 w.page_setup.fitToHeight=1
 w.page_margins=PageMargins(left=.18,right=.18,top=.2,bottom=.2,footer=.1,header=.1)
 w.print_options.horizontalCentered=True
 w.sheet_properties.tabColor=teal if len(wb.sheetnames)<3 else '55728B'
 w.append(head)
 w.row_dimensions[1].height=h
 assert len(head)==len(widths)
 for c,width in zip(w[1],widths):
  w.column_dimensions[c.column_letter].width=width
  c.fill=fill(teal)
  c.alignment=Alignment(horizontal='center',vertical='center',wrap_text=True,indent=0)
  c.font=font(True,'FFFFFF',10.5)
 return w
def add(w,vals,fmt={},best=0,change=(),group=6,height=25,left=()):
 w.append(vals)
 i=w.max_row
 w.row_dimensions[i].height=height
 for j,c in enumerate(w[i],1):
  fg,bg,bold='153549',('F1F6FC' if i%2==0 else 'E5F4EF'),False
  if j in change:
   fg='00654E' if c.value>0 else ('AE4127' if c.value<0 else '456378')
  if j==best: fg,bg,bold='00543F','B7E8D1',True
  if j in fmt:c.number_format=fmt[j]
  c.fill=fill(bg)
  c.font=font(bold,fg,11)
  c.alignment=Alignment(horizontal='left' if j in left else 'center',vertical='center',wrap_text=j in left,indent=1 if j in left else 0)
  if i>2 and (i-2)%group==0:c.border=Border(top=Side(style='medium',color='73ADA8'))
def finish(w,flt=True):
 if flt:w.auto_filter.ref=w.dimensions
 w.print_area=w.dimensions
def note(c,txt):
 c.comment=Comment(txt,'实验记录')
 c.comment.width=300
 c.comment.height=94
abc=['人工训练','源域验证','目标测试']
base=[17,17,21]
headers=abc+['Kaggle 原图\n实验二至四','大模型伪标签\n实验二至四','实验一 · Dice\n纯人工训练\n不用 Kaggle','实验二 · Dice\n伪标签预训练\n再人工微调','实验三 · Dice\n师生联合训练\n选回人工预热','实验四 · Dice\n结构辅助预训练\n再人工微调']
w=sheet('四个实验横向对比',headers,base+[16,17,17,17,20,19],58)
main_sheet=w
for i in range(4,6): w.cell(1,i).fill=fill('236373')
for i in range(6,10):w.cell(1,i).fill=fill('125B63')
for d,n,abcvals,sc in rows():
 add(w,abcvals+[K,K]+sc,{4:'"各 "'+amount,5:'"各 "'+amount,**{i:'0.0000' for i in range(6,10)}},6+sc.index(max(sc)))
for col,t in {'A':'每张 FIVES 训练图对应一张人工血管标注。四个实验共用相同的人工训练子集。','B':'固定用另外 20 张带人工标注的 FIVES 图选模型，不计入人工训练张数。','C':'FIVES 官方测试集、DRIVE 公开训练部分和 STARE-AH 在本实验中均只用于测试。','D':'实验一用 0 张。实验二、三、四各使用同一批 7,701 张 Kaggle 原图。','E':'实验一用 0 张。实验二、三、四各使用 7,701 张大模型生成的血管掩膜，每张对应一张 Kaggle 原图。','F':'同一行比较四个测试 Dice，越高越好。绿色加粗标出本行最高值。','H':'六档均完成联合训练，但验证集均选中联合前的人工预热模型。此列分数不能视作教师训练增益。'}.items():note(w[col+'1'],t)
finish(w)
w=sheet('与纯人工比较',abc+['实验一\n基线 Dice','实验二减一\n百分点','实验三减一\n保留预热 · 百分点','实验四减一\n百分点','实验四减二\n结构差异 · 百分点','本行最高 Dice\n对应实验'],base+[16,16,22,16,22,19])
cn=['实验一','实验二','实验三','实验四']
for d,n,a,s in rows():
 ds=[(v-s[0])*100 for v in s[1:]]+[(s[3]-s[1])*100]
 add(w,a+[s[0]]+ds+[cn[s.index(max(s))]],{4:'0.0000',5:pp,6:pp,7:pp,8:pp},change=(5,6,7,8))
finish(w)
w=sheet('逐项用量与结果',['实验及训练方式']+abc+['人工训练标注','Kaggle 原图','大模型伪标签','测试 Dice','较实验一\n百分点','选中的模型'],[28]+base+[16,16,17,14,15,20],40,75)
w.page_setup.fitToHeight=0
methods=['实验一 · 纯人工训练','实验二 · 伪标签预训练','实验三 · 师生联合','实验四 · 结构辅助预训练']
for d,n,a,s in rows():
 for i,m in enumerate(M):
  k=K if i else 0
  add(w,[methods[i]]+a+[n,k,k,s[i],100*(s[i]-s[0]),['纯人工训练','人工微调后','联合前人工预热','人工微调后'][i]],{5:amount,6:amount,7:amount,8:'0.0000',9:pp},change=(9,),group=4)
finish(w)
w=sheet('训练前后对照',abc+['实验一、三\n人工预热后','实验一\n继续人工训练','实验三\n选回预热','实验二\n伪标签预训练后','实验二\n人工微调后','实验四\n结构预训练后','实验四\n人工微调后'],base+[16,17,14,19,16,17,16],40,75)
for d,n,a,s in rows():
 add(w,a+[score(S[d,n,'warmup']),s[0],s[2],score(S[d,0,'pseudo']),s[1],score(S[d,0,'structure']),s[3]],{i:'0.0000' for i in range(4,11)})
finish(w)
notes=[
('怎么看主表','每行固定人工训练量和测试集，横向比较四个测试 Dice。绿色加粗为该行最高分。用“目标测试”筛选可只看一个数据集。'),
('人工图和标注','FIVES 共 800 张，每张配一张人工血管标注。600 张中留 20 张验证，从余下 580 张中分档训练。另 200 张只测试。'),
('标注用量','训练 16 张时，用 16 张人工标注训练，另用 20 张人工标注选模型。每档的训练和验证共用 N + 20 张标注，测试标注只用于评分。'),
('外部测试','DRIVE 公开训练部分的 20 张、STARE 的 20 张（AH 标注）在此研究中全部留作外部测试，均未参与训练或选模型。'),
('Kaggle 与伪标签','7,714 对中剔除 13 对疑似重复样本。实验二至四各使用同一批 7,701 张原图，每张配一张大模型血管伪标签。按不同原图计数，重复训练不累加。'),
('实验一 · 比较基线','U-Net 随机初始化。先用 FIVES 人工标注训练 4,000 步，从验证最优模型继续人工训练 4,000 步。Kaggle 原图和伪标签均为 0 张。'),
('实验二 · 伪标签预训练','先用 Kaggle 原图和伪标签训练 3 轮，保留全部 U-Net 权重，再用本档 FIVES 人工标注微调 8,000 步。'),
('实验三 · 师生联合','沿用实验一的人工预热模型，复制为教师。联合训练 4,000 步，每步用 1 张人工图和 2 对 Kaggle 数据，教师提供一致性监督。'),
('实验三 · 选模结果','六档均选中联合训练第 0 步，即人工预热模型。联合训练确实执行了，但入选模型没有保留这些更新。与实验一的差值不能归因于师生联合训练。'),
('实验四 · 结构辅助','预训练 3 轮，同时学习伪标签血管分割、骨架和距离图。移除辅助头后用人工标注微调 8,000 步。与实验二比较可看结构辅助的影响。'),
('如何比较','先看实验二、四相对实验一的差值，再看实验四减二。差值按未四舍五入的 Dice 计算，乘 100 得百分点。正值表示提高，负值表示下降。'),
('16 张人工训练图','实验二在 FIVES、DRIVE、STARE-AH 上分别比实验一高 3.74、3.41、22.86 个百分点。实验四也在三个测试集上均高于实验一。'),
('580 张人工训练图','实验二在 FIVES 和 DRIVE 分别下降 0.66 和 1.43 个百分点，在 STARE-AH 提高 18.30 个百分点。收益随数据集和训练量变化。'),
('结论的范围','固定种子 2026。仅用 FIVES 验证集选模型，按测试图逐张计算 Dice 后取平均。实验二和四额外使用预训练算力，单次结果不能证明稳定提升。')]
w=sheet('训练方法与结论',['项目','训练流程、数据来源与结果解读'],[30,110],30,85)
for a in notes:add(w,a,height=40,group=5,left=(2,))
finish(w,False)
metrics=['dice','iou','cldice','precision','recall','specificity','accuracy','roc_auc','pr_auc','mcc']
for nm,rawdata in [('完整指标',raw),('阶段指标',list(S.values()))]:
 w=sheet(nm,['实验或阶段','人工训练','目标测试','选中步数','验证 Dice','测试 Dice','IoU','clDice','精确率','召回率','特异度','准确率','ROC AUC','PR AUC','MCC'],[30,17,21]+[14]*12,35,75)
 w.page_setup.fitToHeight=0
 for r in rawdata:
  d=r['dataset']
  mn=methods[M.index(r['method'])] if nm=='完整指标' else {'pseudo':'实验二 · 预训练后','structure':'实验四 · 预训练后','warmup':'实验一、三 · 人工预热后'}[r['method']]
  if mn==methods[2]:mn='实验三 · 选回人工预热'
  add(w,[mn,label('FIVES',r['labeled_count'] or 0),label(names[d],tests[d]),int(r['selected_step']),float(r['validation_dice']) if r['validation_dice'] else '未使用']+[float(r[k]) for k in metrics],{j:'0.0000' for j in range(5,16)},group=3)
 finish(w)

# Keep the same readable names used by the prior study.
main_xlsx=p/'四个实验数据与结果.xlsx'
wb.save(main_xlsx)
for alias in ('四个实验横向对比.xlsx','四个实验训练流程与结果.xlsx'):
    shutil.copyfile(main_xlsx,p/alias)



# Also provide a compact Markdown copy for quick inspection.
main=p/'四个实验数据与结果.md'
headers=[c.value.replace('\\n',' / ') for c in main_sheet[1]]
lines=['# 新伪标签四个实验结果','','| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']
for row in list(main_sheet.values)[1:]:
    vals=[]
    for x in row:
        if isinstance(x,float): vals.append(f'{x:.4f}')
        else: vals.append(str(x))
    lines.append('| '+' | '.join(vals)+' |')
lines += ['', '实验一使用 0 张 Kaggle 原图和 0 张大模型伪标签。实验二至四各使用 7701 张 Kaggle 原图和 7701 张伪标签。实验三的主分数沿用验证集选出的模型，同时单独记录最后一步联合模型。']
main.write_text('\n'.join(lines)+'\n',encoding='utf-8')
