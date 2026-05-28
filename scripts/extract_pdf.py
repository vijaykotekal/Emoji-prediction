from PyPDF2 import PdfReader
import sys, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
pdf_path = os.path.join(ROOT, 'docs', 'Speech Analytics.pdf')
out_path = os.path.join(ROOT, 'docs', 'speech_analytics_extracted.txt')
tmp_path = out_path + '.tmp'
reader = PdfReader(pdf_path)
with open(tmp_path, 'w', encoding='utf-8') as f:
    for i, page in enumerate(reader.pages):
        try:
            txt = page.extract_text()
        except Exception:
            txt = ''
        f.write(f'--- PAGE {i+1} ---\n')
        if txt:
            f.write(txt + '\n')
        else:
            f.write('[no extractable text]\n')
os.replace(tmp_path, out_path)
print('Wrote', out_path)
