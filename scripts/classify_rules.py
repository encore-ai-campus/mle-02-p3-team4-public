"""규칙 기반 인용 관계 초벌 라벨 (기준선). 정밀도가 낮아(CRITIQUES/IMPROVES 후보 53개 중 17개만 맞음) LLM+사람 검수의 비교 기준으로만 쓴다."""
import json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
w=json.load(open(ROOT/'data_private'/'s2_seed_graph.json'))
alias=json.load(open(ROOT/'scripts'/'cited_aliases.json'))
P={p['arxiv']:p for p in w['papers']}
_UNUSED_YEAR={'1706.03762':2017,'1810.04805':2018,'2005.14165':2020,'2005.11401':2020,'2002.08909':2020,'2004.04906':2020,'2007.01282':2020,'2004.12832':2020,'2112.04426':2021,'2208.03299':2022,'2301.12652':2023.0,'2302.00083':2023.1,'2310.11511':2023.8,'2305.06983':2023.4,'2401.15884':2024,'2212.10496':2022.9,'2404.16130':2024.3,'2309.15217':2023.7,'2307.03172':2023.5,'2210.03629':2022.8,'2302.04761':2023.1,'2201.11903':2022,'2203.02155':2022.2,'2302.13971':2023.15,'2307.09288':2023.55,'2312.10997':2023.95,'2202.03629':2022.1,'1809.09600':2018,'2009.02252':2020.7,'2112.09118':2021.9,'2212.10509':2022.95,'2405.14831':2024.4,'2210.03350':2022.8}
# arXiv ID gives first-version date: YYMM


# ==============================================================
# arXiv ID 를 시점 값으로 바꾼다.
# 입력: arXiv ID / 반환: 연도 (소수)
# ==============================================================
def v1(a): return 2000+int(a[:2])+ (int(a[2:4])-1)/12
CUE=[('CRITIQUES',r"costly|expensive|limitation|suffer|fail|drawback|shortcoming|not designed|requires? (task-specific|manual|access)|cannot|struggle|less effective|inaccurate|non-essential|unnecessary|inappropriate|issue"),
     ('IMPROVES',r"unlike|in contrast|instead of|we find .* more suitable|outperform|improv|better than|exceed|surpass|main difference|while (recent|prior) work"),
     ('COMPARES',r"compar|baseline|competitive with|underperform|vs\.?|SOTA|state of the art|state-of-the-art|evaluated"),
     ('USES',r"\bwe use\b|we follow|following|based on|initiali[sz]e|we adopt|provided by|implemented|we rely|our .* (is|are) based|as our|we employ|follows previous|follow (prior|previous)")]
rows=[];edges=[]
for i,e in enumerate(w['edges']):
    a=alias[e['cited']]
    temporal_bad = v1(e['citing']) < v1(e['cited']) - 0.01
    labs=[];ev={}
    for j,c in enumerate(e['contexts']):
        mention=any(x in c for x in a) or bool(re.search(r"\[\d+(,\s*\d+)*\]",c))
        cl=[k for k,rx in CUE if re.search(rx,c,re.I)] or ['BACKGROUND']
        if not mention: cl=['UNCLEAR_TARGET']
        rows.append({'edge':i,'ctx':j,'citing':e['citing'],'cited':e['cited'],'labels':'|'.join(cl),'text':c})
        for k in cl: ev.setdefault(k,j)
        labs+=cl
    if temporal_bad: labs=['CITES_NEWER_VERSION']+labs
    if not e['contexts']: labs=['NO_CONTEXT']
    order=['CITES_NEWER_VERSION','CRITIQUES','IMPROVES','COMPARES','USES','BACKGROUND','UNCLEAR_TARGET','NO_CONTEXT']
    s=[k for k in order if k in labs]
    edges.append({'edge':i,'citing':e['citing'],'cited':e['cited'],'citing_title':P[e['citing']]['title'],'cited_title':P[e['cited']]['title'],'s2_intents':'|'.join(e['intents'] or []),'s2_influential':e['influential'],'draft_labels':'|'.join(s),'n_ctx':len(e['contexts']),'evidence':{k:e['contexts'][v] for k,v in ev.items() if k in('CRITIQUES','IMPROVES','COMPARES','USES')}})
json.dump({'edges':edges,'contexts':rows},open(ROOT/'data_private'/'draft_labels.json','w'),ensure_ascii=False,indent=1)
from collections import Counter
print(Counter(r['labels'].split('|')[0] for r in rows))
print(Counter(x for e in edges for x in e['draft_labels'].split('|')))
print('cites newer version',[(P[e['citing']]['title'][:25],P[e['cited']]['title'][:25]) for e in edges if 'CITES_NEWER_VERSION' in e['draft_labels']])
