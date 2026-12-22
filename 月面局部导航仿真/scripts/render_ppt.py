import os, win32com.client as win32
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ppt = os.path.join(ROOT, '课程资料', '初版汇报', '题目2-汇报PPT-月球南极局部卫星导航方案.pptx')
outdir = os.path.join(ROOT, '月面局部导航仿真', 'render')
os.makedirs(outdir, exist_ok=True)
for f in os.listdir(outdir):
    if f.endswith('.png'): os.remove(os.path.join(outdir, f))
app = win32.Dispatch('PowerPoint.Application')
pres = app.Presentations.Open(ppt, True, False, True)
try:
    for i in range(1, pres.Slides.Count + 1):
        pres.Slides.Item(i).Export(os.path.join(outdir, f's{i:02d}.png'), 'PNG', 1600, 900)
    print('exported', pres.Slides.Count)
finally:
    pres.Close(); app.Quit()
