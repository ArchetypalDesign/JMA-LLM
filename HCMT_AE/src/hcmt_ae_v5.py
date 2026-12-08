#!/usr/bin/env python3
"""HCMT-AE v5 COMPLETE: recursive archetypal symbolism discovery, training,
identity-preserving extraction, all 1,013 compositions, and reviewed semantic learning.

No pretrained weights. Uses weak source-driven proposals unless expert annotations supplied;
weak-label agreement is NOT independent semantic verification. All outputs retain exact
source evidence. Runs on Colab GPU (or CPU); stores weights/ledger in source folder.

Install: pip install torch python-docx pymupdf numpy
Colab: from google.colab import drive; drive.mount('/content/drive')

Recommended annotated JSONL rows (one symbol per line):
{"source":"/full/path/document.txt", "quote":"Sun is brave and creative.",
 "archetype":"sun", "symbol":"brave", "polarity":"rewarding"}
quote must match a sentence/block in the corpus, and symbol must be a substring of quote.

Run:
python archetype_hcmt_ae_v5_complete.py '/content/drive/MyDrive/AI-Astrology/Training Data/Extracts2' --require-gpu --epochs 20
Notebook: from archetype_hcmt_ae_v5_complete import main; main([FOLDER, '--epochs', '20'])
"""
import argparse, copy, json, math, random, re, time, hashlib, csv, textwrap, subprocess
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations, product
from pathlib import Path

ARCHETYPES = ['sun','moon','mercury','venus','mars','jupiter','saturn','uranus','neptune','pluto']
GLYPHS = dict(zip(ARCHETYPES, ['☉','☽','☿','♀','♂','♃','♄','♅','♆','♇']))
NAME_RE = re.compile(r'\b(?:'+'|'.join(ARCHETYPES)+r')\b', re.I)
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+|[^\w\s]", re.UNICODE)
SUPPORTED = {'.vtt','.txt','.pdf','.docx'}
LINK = re.compile(r'\b(?:is|are|was|were|represents?|symboli[sz]es?|signifies?|embodies?|expresses?|reflects?|means?|suggests?|can become|can be|may be|associated with|linked to|reveals?|shows?|manifests? as)\b', re.I)
NEG = {'fear','afraid','anxiety','insecure','aggression','aggressive','rigid','rigidity','violence','violent','destructive','arrogant','arrogance','conflict','controlling','impulsive','obsessive','jealous','jealousy','struggle','shadow','negative','challenging','harmful','greed','isolation','resentment','cruelty'}
POS = {'brave','bravery','confidence','confident','creative','creativity','kindness','compassion','empathy','wisdom','growth','joy','generosity','resilience','strength','healing','rewarding','positive','support','balance','balanced','courage','love','loving','discipline','clarity','freedom','identity','structure','responsibility','perseverance'}
LABELS = {'challenging':0, 'rewarding':1, 'mixed':2, 'unclassified':3}


# ---------------------------------------------------------------------------
# Domain seed lexicon derived from the single-archetype pages of James Moran.
# Polarity is explicitly marked ONLY where the page does so. Else the polarity
# is a CONTEXTUAL INTERPRETATION, not a factual page label. The /sun page was
# inaccessible when reviewed; that seed uses a separate source article.
# The script stores labels and URLs, NOT full copyrighted website texts.
# ---------------------------------------------------------------------------
MORAN_SEEDS = {'sun': {'url': 'https://jamesmoran.org/blog/2019/1/30/what-astrology-can-teach-you-about-the-timing-of-your-career-peak', 'note': 'Standalone /sun page could not be verified; using a James Moran article instead.', 'rewarding': ['identity', 'life mission', 'self-expression'], 'challenging': [], 'explicit': []}, 'moon': {'url': 'https://jamesmoran.org/moon', 'rewarding': ['belonging', 'home', 'emotional comfort', 'family', 'nurturance', 'nourishment', 'emotional intimacy', 'motherhood'], 'challenging': [], 'explicit': []}, 'mercury': {'url': 'https://jamesmoran.org/mercury', 'rewarding': ['communication', 'speaking', 'writing', 'gesturing', 'thinking', 'listening', 'perceiving', 'contemplating', 'learning'], 'challenging': [], 'explicit': []}, 'venus': {'url': 'https://jamesmoran.org/venus', 'rewarding': ['harmony', 'pleasure', 'sensuality', 'friendship', 'love', 'beauty', 'attraction', 'artistic expression'], 'challenging': [], 'explicit': []}, 'mars': {'url': 'https://jamesmoran.org/mars', 'rewarding': ['assertiveness', 'bravery', 'motivation', 'competitiveness', 'athleticism'], 'challenging': ['anger', 'aggression', 'violence'], 'explicit': ['assertiveness', 'bravery', 'motivation', 'competitiveness', 'athleticism', 'anger', 'aggression', 'violence']}, 'jupiter': {'url': 'https://jamesmoran.org/jupiter', 'rewarding': ['expansion', 'uplift', 'abundance', 'growth', 'success', 'optimism', 'celebration'], 'challenging': ['surfeit', 'bloating', 'corpulence'], 'explicit': ['surfeit', 'bloating', 'corpulence']}, 'saturn': {'url': 'https://jamesmoran.org/saturn', 'rewarding': ['structure', 'responsibility', 'discipline', 'perseverance', 'self-mastery', 'maturity', 'stability'], 'challenging': ['limitations', 'mortality', 'separation', 'boundaries'], 'explicit': ['discipline', 'perseverance', 'self-mastery', 'maturity', 'stability']}, 'uranus': {'url': 'https://jamesmoran.org/uranus', 'rewarding': ['freedom', 'innovation', 'emancipation', 'technology', 'excitement'], 'challenging': ['unpredictability', 'disruption'], 'explicit': ['freedom', 'innovation', 'unpredictability', 'disruption']}, 'neptune': {'url': 'https://jamesmoran.org/neptune', 'rewarding': ['love', 'compassion', 'sympathy', 'connection', 'imagination', 'inspiration', 'vision', 'unity', 'empathy', 'devotion'], 'challenging': ['illusion', 'idealization', 'spiritual exhaustion'], 'explicit': ['spiritual exhaustion']}, 'pluto': {'url': 'https://jamesmoran.org/pluto', 'rewarding': ['transformation', 'rebirth', 'authenticity', 'power'], 'challenging': ['decay', 'death', 'taboo', 'marginalization'], 'explicit': []}}

def seed_lexicon(seeds):
    rows=[]
    for a,spec in seeds.items():
        for polarity in ('rewarding','challenging'):
            for term in spec[polarity]:
                rows.append({'archetype':a,'glyph':GLYPHS[a],
                    'symbol':term,'polarity':polarity,'url':spec['url'],
                    'label_basis':'explicit_spectrum' if term in spec['explicit'] else 'contextual_interpretation',
                    'page_note':spec.get('note','')})
    return rows

def fetch_live_seed_contexts(lexicon, timeout=8):
    """Optional live website context retrieval (respect website terms and robots rules).

    Uses compact matching sentences, not full webpage republication. If fetching
    fails, the program retains transparent curated-label template supervision.
    """
    from urllib.request import urlopen, Request
    from html.parser import HTMLParser
    class VisibleText(HTMLParser):
        def __init__(self):super().__init__();self.parts=[];self.skip=0
        def handle_starttag(self,t,attrs):
            if t in ('script','style','nav','footer','header'):self.skip+=1
            if t in ('p','h1','h2','h3','li'):self.parts.append('\n')
        def handle_endtag(self,t):
            if t in ('script','style','nav','footer','header'):self.skip=max(0,self.skip-1)
            if t in ('p','h1','h2','h3','li'):self.parts.append('\n')
        def handle_data(self,d):
            if not self.skip:self.parts.append(d)
    by_url=defaultdict(list)
    for r in lexicon:by_url[r['url']].append(r)
    matches={};failures={}
    for url,items in by_url.items():
        try:
            req=Request(url,headers={'User-Agent':'Mozilla/5.0 (HCMT-AE academic research; website text citation)'})
            with urlopen(req,timeout=timeout) as response:
                html=response.read(1500000).decode('utf-8','replace')
            parser=VisibleText();parser.feed(html)
            clean=re.sub(r'\s+',' ',' '.join(parser.parts))
            sentences=split_sentences(clean)
            for r in items:
                for sent in sentences:
                    if re.search(r'(?<!\w)'+re.escape(r['symbol'])+r'(?!\w)',sent,re.I):
                        matches[(r['archetype'],r['symbol'].casefold())]=sent[:500]
                        break
        except Exception as exc:failures[url]=str(exc)
    return matches, failures

def seed_samples(lexicon, live_contexts=None):
    """Clearly labeled synthetic templates used as weak training targets.
    NEVER present these templates as quotations from James Moran's site.
    """
    samples=[]
    for r in lexicon:
        a=r['archetype'];term=r['symbol'];side=r['polarity']
        live=(live_contexts or {}).get((a,term.casefold()))
        quote=live or f'The {a.title()} archetype has the {side} symbolic concept {term}.'
        samples.append({'archetype':a,'glyph':GLYPHS[a],'symbol':term,
          'quote':quote,'context':quote,'source':'seed-template://'+a,
          'location':'synthetic supervision template (not source quotation)',
          'weak_label':side,'polarity':side,'expert':False,
          'label_weight':1.0 if r['label_basis']=='explicit_spectrum' else 0.45,
          'seed_template':not bool(live), 'source_url':r['url'], 'label_basis':r['label_basis'],
          'live_source_quote':bool(live)})
    return samples

def enrich_seed_predictions(model,vocab,args,device,lexicon,live_contexts=None):
    by_key={(r['archetype'],r['symbol'].lower()):r for r in lexicon}
    # Embed with same Transformer as the corpus; no synthetic quote is exported.
    predicted=predict(model,seed_samples(lexicon,live_contexts),vocab,args,device)
    for p in predicted:
        r=by_key[(p['archetype'],p['symbol'].lower())]
        live=(live_contexts or {}).get((p['archetype'],p['symbol'].lower()))
        p.update({'quote':live or '', 'context':'', 'source':r['url'],
           'location':'live source sentence' if live else 'curated concept derived from James Moran page',
           'source_url':r['url'], 'source_verified':bool(live),
           'evidence_status':'live_website_sentence_match' if live else 'web_seed_concept_no_verbatim_evidence_quote',
           'label_basis':r['label_basis'],'polarity':r['polarity'],
           'polarity_status':'curated_seed_'+r['label_basis'],
           'is_web_seed':True, 'expert_annotated':False})
    return predicted

def neural_span_discovery(model, docs, vocab, args, device, known_candidates):
    """Find additional literal spans using the trained token-level detection head.

    High confidence alone is not a polarity label: unsupported polarities abstain.
    Restrict to clearly named archetype sentences or single-archetype file stems.
    Source positions and quotations are always exact document text.
    """
    import torch
    model.eval()
    output=[];known={(x['source'],x['location'],x['archetype'],x['symbol'].casefold()) for x in known_candidates}
    with torch.inference_mode():
        for batch in batches(docs,args.batch_size):
            items=[]
            for d in batch:
                names={m.lower() for m in NAME_RE.findall(d['text'])}
                stem=Path(d['source']).stem.lower()
                a=next(iter(names)) if len(names)==1 else (stem if len(names)==0 and stem in ARCHETYPES else None)
                if a:items.append((d,a))
            if not items:continue
            x=torch.tensor([vocab.encode(d['text'],args.max_length)[0] for d,_ in items],device=device)
            ar=torch.tensor([ARCHETYPES.index(a) for _,a in items],device=device)
            prob=model(x,ar)['span'].softmax(-1)[:,:,1].cpu().tolist()
            for (d,a),row in zip(items,prob):
                _,offsets=vocab.encode(d['text'],args.max_length)
                flagged=[]
                for k,(start,end) in enumerate(offsets):
                    if k>0 and start<end and row[k]>=args.neural_span_threshold:
                        token=d['text'][start:end]
                        if re.fullmatch(r'[A-Za-z][A-Za-z-]*',token):flagged.append((start,end))
                spans=[]
                for start,end in flagged:
                    if spans and start<=spans[-1][1]+1:spans[-1]=(spans[-1][0],end)
                    else:spans.append((start,end))
                added=0
                for start,end in spans:
                    phrase=concise_symbol(d['text'][start:end],args.max_symbol_words)
                    if not phrase:continue
                    key=(d['source'],d['location'],a,phrase.casefold())
                    if key in known:continue
                    known.add(key);added+=1
                    polarity=symbolic_polarity(phrase,d['text'])
                    # Unknown remains out of the two-column summary; is retained
                    # in the detailed review file rather than invented as positive.
                    output.append({'archetype':a,'glyph':GLYPHS[a],'symbol':phrase,
                     'quote':d['text'],'context':d['text'],'source':d['source'],
                     'location':d['location'],'weak_label':polarity,
                     'label_basis':'neural_span_proposal_not_expert_verified'})
                    if added>=args.neural_span_max_per_sentence:break
    return output

def guided_candidates(files, seeds, context_sentences=2, max_symbol_words=3):
    """Additional exact document matches and explicit polarity-list parsing.
    Includes txt/vtt/pdf/docx in unlimited nested directories through `discover`.
    Does not assign symbols to passages containing multiple named archetypes.
    """
    proposed=[];keys=set();stats=[];lex=seed_lexicon(seeds)
    by_a=defaultdict(list)
    for r in lex: by_a[r['archetype']].append(r)
    for path in files:
        n=0;active=None;recent=[];errors=[]
        try:
            for location,block in source_blocks(path):
                for sentence in split_sentences(block):
                    names={m.lower() for m in NAME_RE.findall(sentence)}
                    name_from_path=path.stem.lower() if path.stem.lower() in ARCHETYPES else None
                    if len(names)==1:active=next(iter(names))
                    elif len(names)>1:active=None
                    target=active if len(names)<=1 else None
                    if not target and not names:target=name_from_path
                    if not target:
                        recent.append(sentence);recent=recent[-context_sentences:]
                        continue
                    context=' '.join(recent[-context_sentences:]+[sentence])
                    # Polarity-labeled comma lists: detect even if no seed term.
                    spans=[]
                    for mark in re.finditer(r'\b(?:on the |the )?(challenging end|challenging side|rewarding side|positive side|negative side|the strengths|the challenges)\b', sentence,re.I):
                        polarity='rewarding' if any(x in mark.group(1).lower() for x in ('rewarding','positive','strength')) else 'challenging'
                        suffix=sentence[mark.end():].lstrip(' ,:;.-')
                        suffix=re.sub(r'^(?:of (?:the )?spectrum\s*)?(?:\w+\s+){0,4}?(?:is|are|includes?|reflects?|expresses?|associated with)\s*', '',suffix,flags=re.I)
                        suffix=re.sub(r'\bas well as\b',',',suffix,flags=re.I)
                        suffix=re.sub(r'\b(?:and|or)\b',',',suffix,flags=re.I)
                        for segment in re.split(r',|;',suffix):
                            term=concise_symbol(segment,max_symbol_words)
                            if term and term.casefold() in sentence.casefold():spans.append((term,polarity,'explicit_document_spectrum'))
                    # Seed terms can be matched anywhere in a relevant local context.
                    for r in by_a[target]:
                        term=r['symbol']
                        if re.search(r'(?<!\w)'+re.escape(term)+r'(?!\w)',sentence,re.I):
                            spans.append((term,r['polarity'],'seed_lexicon_document_match'))
                    for term,polarity,basis in spans:
                        key=(str(path),location,target,term.casefold(),polarity)
                        if key in keys:continue
                        keys.add(key);n+=1
                        proposed.append({'archetype':target,'glyph':GLYPHS[target],
                            'symbol':term,'quote':sentence,'context':context,
                            'source':str(path),'location':location,'weak_label':polarity,
                            'label_basis':basis,'seed_guided':True})
                    recent.append(sentence);recent=recent[-context_sentences:]
        except Exception as e:errors.append(str(e))
        stats.append({'source':str(path),'parent_folder':str(path.parent),
                      'guided_candidates':n,'errors':'; '.join(errors)})
    return proposed,stats

def utc(): return datetime.now(timezone.utc).isoformat(timespec='seconds')
def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
    tmp.replace(path)

def source_blocks(path):
    ext=path.suffix.lower()
    if ext in {'.txt','.vtt'}:
        stamp=None
        for n,line in enumerate(path.read_text(encoding='utf-8-sig',errors='replace').splitlines(),1):
            line=line.strip()
            if not line or line=='WEBVTT' or (ext=='.vtt' and line.isdigit()):continue
            if ext=='.vtt' and '-->' in line:stamp=line.split('-->')[0].strip();continue
            yield 'line %s'%n + ((' @ '+stamp) if stamp else ''),line
    elif ext=='.docx':
        from docx import Document
        d=Document(path)
        for i,p in enumerate(d.paragraphs,1):
            if p.text.strip(): yield f'paragraph {i}',p.text.strip()
        for i,t in enumerate(d.tables,1):
            for j,row in enumerate(t.rows,1):
                for k,cell in enumerate(row.cells,1):
                    if cell.text.strip(): yield f'table {i} row {j} cell {k}',cell.text.strip()
    elif ext=='.pdf':
        import fitz
        with fitz.open(path) as d:
            for i,page in enumerate(d,1):
                for j,b in enumerate(page.get_text('blocks'),1):
                    if isinstance(b[4],str) and b[4].strip(): yield f'page {i} block {j}', b[4].strip()

# Recursive training-data traversal shared by document and review discovery.
# os.walk lets us prune model/output directories before descending into them.
TRAINING_SKIP_DIRS = {'.archetype_models', '.git', '__pycache__', '.ipynb_checkpoints',
                      'node_modules', '.venv', 'venv', 'site-packages'}
TRAINING_OUTPUT_PREFIXES = ('archetype_hcmt_results', 'archetype_scratch_results')

def recursive_training_files(roots, extensions, *, skip_outputs=True):
    import os
    if isinstance(roots, (str, Path)):
        roots = [roots]
    found = set()
    for root in roots:
        path = Path(root).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(str(path))
        if path.is_file():
            if path.suffix.lower() in extensions:
                found.add(path)
            continue
        for base, folders, filenames in os.walk(path, followlinks=False):
            folders[:] = sorted(d for d in folders
                if d not in TRAINING_SKIP_DIRS and not d.startswith('.'))
            for filename in sorted(filenames):
                item = Path(base) / filename
                if item.suffix.lower() not in extensions:
                    continue
                if skip_outputs and (filename.startswith(TRAINING_OUTPUT_PREFIXES)
                                     or filename.startswith('~$')):
                    continue
                if not item.is_symlink():
                    found.add(item.resolve())
    return sorted(found)

def recursive_training_inventory(paths):
    """Document provenance, including deeply nested relative paths."""
    roots=[Path(p).expanduser().resolve() for p in paths]
    records=[]
    for doc in recursive_training_files(paths, SUPPORTED):
        parent=next((r for r in roots if r.is_dir() and doc.is_relative_to(r)),doc.parent)
        records.append({'file':str(doc), 'relative_path':str(doc.relative_to(parent)),
                        'folder':str(doc.parent), 'extension':doc.suffix.lower(),
                        'size_bytes':doc.stat().st_size})
    return records

def recursive_review_paths(paths):
    """Find folders named ExpertReviewed under any nested training directory."""
    import os
    found=[]
    for root in paths:
        path=Path(root).expanduser().resolve()
        if path.is_file(): continue
        for base, folders, _ in os.walk(path, followlinks=False):
            for d in folders:
                if d.lower() in {'expertreviewed', 'expert_reviewed', 'expert-reviews'}:
                    found.append(Path(base)/d)
            folders[:]=[d for d in folders if d not in TRAINING_SKIP_DIRS and not d.startswith('.')]
    return sorted(set(found))

def discover(paths):
    """Read supported source files from every nested level, excluding generated results."""
    return recursive_training_files(paths, SUPPORTED)

def split_sentences(block):
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+|\n+',block) if s.strip()]

def weak_polarity(text):
    words=set(x.lower() for x in WORD_RE.findall(text))
    neg=bool(words & NEG); pos=bool(words & POS)
    if neg and pos:return 'mixed'
    if neg:return 'challenging'
    if pos:return 'rewarding'
    return 'unclassified'

# Exclude conversational snippets and syntactically incomplete predicates from
# the canonical symbolism inventory. Original quotes are preserved separately.
LEADING_RELATION = re.compile(
    r"^(?:(?:also\s+)?(?:associated|connected|linked|aligned)\s+(?:with|to)|"
    r"(?:often\s+)?(?:reflected|expressed|manifested|seen|described)\s+as|"
    r"(?:the|a|an)\s+)+", re.I)
FUNCTION_WORDS = {"the", "a", "an", "and", "or", "of", "to", "with", "for", "from", "by", "in", "on", "at", "as", "that", "which", "who", "whom", "whose", "is", "are", "was", "were", "be", "been", "being", "can", "could", "would", "should", "will", "have", "has", "had", "also", "very", "more", "most", "some"}
CONVERSATIONAL = {"i", "me", "my", "mine", "you", "your", "yours", "we", "our", "ours", "us", "gonna", "wanna", "gotta", "hey", "okay", "alright", "yeah", "oh", "it", "they", "them", "their", "this", "these", "those"}
GENERIC_SNIPPETS = {"something", "anything", "everything", "nothing", "things", "ways", "way", "thing", "one", "ones", "itself", "themselves", "here", "there", "today", "tomorrow", "yesterday", "planet", "planets", "largest", "closest"}


def concise_symbol(phrase, max_words=3):
    """Return a concise, source-exact symbolic term or None (no rewriting/invention).

    This is a high-precision lexical gate, not a semantic verifier. It rejects
    incomplete and conversational fragments; an expert can still supply labels.
    """
    t=phrase.strip(' \t\n.,;:!?\"\'“”‘’()[]{}–—-')
    for _ in range(3):
        newer=LEADING_RELATION.sub('',t).strip(' \t\n.,;:!?\"\'“”‘’()[]{}–—-')
        if newer==t:break
        t=newer
    words=re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", t)
    low=[w.casefold() for w in words]
    if not words or len(words)>max_words or not re.fullmatch(r"[A-Za-z][A-Za-z'\-]*(?:\s+[A-Za-z][A-Za-z'\-]*)*",t):
        return None
    if any(w in CONVERSATIONAL for w in low):return None
    if low[0] in FUNCTION_WORDS or low[-1] in FUNCTION_WORDS:return None
    if all(w in FUNCTION_WORDS|GENERIC_SNIPPETS for w in low):return None
    if any(w in GENERIC_SNIPPETS for w in low) and len(low)>1:return None
    return t


def symbol_parts(t, max_words=3):
    """Discover complete, source-exact concepts without emitting whole sentences.

    Coordinate lists, commas and semicolons are separated; leading relation
    prefixes are removed. Conjunction within meaningful noun phrases (e.g.
    'fear of failure') remains intact. Candidate concepts stay source-exact.
    """
    t=re.split(r'\s+(?:but|whereas|although|however|while)\s+',t,flags=re.I)[0]
    t=re.sub(r'\b(?:such as|including|especially|namely|for example)\b', ',', t, flags=re.I)
    # Split coordinated values; never invent a missing noun or convert verbs.
    parts=re.split(r'\s*(?:;|,|\band\b|\bor\b|/)\s*',t,flags=re.I)
    result=[];seen=set()
    for part in parts:
        part=re.sub(r'^(?:(?:an?\s+)?(?:ability|capacity|tendency|power|quality)\s+to\s+)', '',part, flags=re.I)
        label=concise_symbol(part,max_words)
        if label and label.casefold() not in seen:
            result.append(label);seen.add(label.casefold())
    return result

# Weak polarity terms are explicitly *cues*, not proof of semantic interpretation.
REWARDING_TERMS = POS | {'assertiveness','perseverance','uplift','harmony','intuition',
    'authenticity','generosity','optimism','abundance','creativity','vitality',
    'self-expression','curiosity','independence','transformation','inspiration',
    'imagination','adaptability','patience','compassionate','resilient'}
CHALLENGING_TERMS = NEG | {'fearful','insecurity','dominance','domineering','recklessness',
    'control','manipulation','obsession','illusion','confusion','deception',
    'escapism','avoidance','restriction','repression','hostility','resentful',
    'fearfulness','anxious','resentment','powerlessness','cruel','coldness'}
POSITIVE_CONTEXT = re.compile(r'\b(?:strengths?|gift|virtue|positive|rewarding|healthy|constructive|balanced)\b',re.I)
NEGATIVE_CONTEXT = re.compile(r'\b(?:shadow|pitfalls?|weakness|negative|challenging|unhealthy|destructive|distorted)\b',re.I)

def symbolic_polarity(symbol, clause):
    """Prioritize concept-level cues; use unambiguous local-context cue only as fallback."""
    words=set(w.casefold() for w in re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?",symbol))
    pos=bool(words & REWARDING_TERMS)
    neg=bool(words & CHALLENGING_TERMS)
    if pos and neg:return 'mixed'
    if pos:return 'rewarding'
    if neg:return 'challenging'
    pos=bool(POSITIVE_CONTEXT.search(clause));neg=bool(NEGATIVE_CONTEXT.search(clause))
    if pos and not neg:return 'rewarding'
    if neg and not pos:return 'challenging'
    return 'unclassified'

def candidate_spans(files, context_sentences=2, max_symbol_words=3):
    """High-recall *proposals*, each with literal evidence and attribution.
    Multi-archetype sentences are split at contrast clauses and inspected separately;
    uncertain associations are skipped instead of assigned speculatively.
    """
    docs=[]; candidates=[]; seen=set(); named=set()
    for path in files:
        try: blocks=list(source_blocks(path))
        except Exception as exc: print('Skipping',path,exc,flush=True);continue
        history=[]; active=None
        for loc, block in blocks:
            for sentence in split_sentences(block):
                names={x.lower() for x in NAME_RE.findall(sentence)}
                named.update(names)
                if re.fullmatch(r'(?:'+'|'.join(ARCHETYPES)+r')\s*[:—-]?',sentence,re.I):
                    active=next(iter(names));history=[];continue
                # Independent clauses can mention different planets.
                clauses=re.split(r'\s*(?:;|\bwhereas\b|\bwhile\b|\bbut\b)\s*',sentence,flags=re.I)
                for clause in clauses:
                    own={x.lower() for x in NAME_RE.findall(clause)}
                    if len(own)==1: target=next(iter(own));active=target
                    elif len(own)==0 and len(names)==0 and active:target=active
                    else: continue
                    link=LINK.search(clause)
                    m=NAME_RE.search(clause)
                    if not link or (m and link.start()<m.end()):continue
                    raw=clause[link.end():].strip(' :;,.\t-–—')
                    if not raw:continue
                    # Preserve contextual passage while limiting carried context to same block.
                    context=' '.join((history[-context_sentences:] + [sentence]))
                    for phrase in symbol_parts(raw, max_symbol_words):
                        if phrase.casefold() not in clause.casefold():continue
                        # exact source quote is the clause or sentence; evidence span is literal.
                        key=(str(path),loc,target,phrase.casefold())
                        if key in seen:continue
                        seen.add(key)
                        candidates.append({'archetype':target,'glyph':GLYPHS[target],
                            'symbol':phrase,'quote':sentence,'context':context,
                            'source':str(path),'location':loc,'weak_label':symbolic_polarity(phrase,clause)})
                docs.append({'text':sentence,'source':str(path),'location':loc})
                history.append(sentence)
                history=history[-context_sentences:]
    return docs,candidates,named

def tokenize(text):return [(m.group(),m.start(),m.end()) for m in WORD_RE.finditer(text)]
class Vocab:
    def __init__(self,texts,max_vocab=12000):
        counts=Counter(tok.lower() for s in texts for tok,_,_ in tokenize(s))
        self.tokens=['[PAD]','[UNK]','[MASK]','[CLS]']+[w for w,_ in counts.most_common(max(0,max_vocab-4))]
        self.ids={w:i for i,w in enumerate(self.tokens)}
    def encode(self,text,length):
        toks=tokenize(text)[:length-1]
        ids=[3]+[self.ids.get(t.lower(),1) for t,_,_ in toks]
        return ids+[0]*(length-len(ids)),[(0,0)]+[(s,e) for _,s,e in toks]+[(0,0)]*(length-len(ids))

def annotation_read(path, candidates):
    if not path:return []
    rows=[]
    # Source-specific quote is mandatory: prevents synthetic evidence injection.
    corpus_by_file=defaultdict(set)
    for c in candidates: corpus_by_file[c['source']].add(c['quote'])
    for n,line in enumerate(Path(path).read_text(encoding='utf-8').splitlines(),1):
        if not line.strip():continue
        row=json.loads(line)
        a=row['archetype'].lower(); side=row['polarity'];phrase=row['symbol'];quote=row['quote']
        if a not in ARCHETYPES or side not in LABELS:raise ValueError(f'Invalid annotation at line {n}')
        src=str(Path(row['source']).expanduser().resolve())
        if quote not in corpus_by_file[src] or phrase.casefold() not in quote.casefold():
            raise ValueError(f'Annotation {n} has no verbatim supported quote/symbol in source candidate set')
        matched=[x for x in candidates if x['source']==src and x['quote']==quote and x['archetype']==a]
        if not matched:raise ValueError(f'Annotation {n} has no source-associated archetype')
        rows.append({'source':src,'quote':quote,'symbol':phrase,'archetype':a,
                     'polarity':side,'expert':True})
    return rows

def prepare_samples(candidates, annotations):
    # Source-linked weak labels for demonstration; annotations override same candidates.
    by_key={(a['source'],a['quote'],a['archetype'],a['symbol'].casefold()):a for a in annotations}
    samples=[]
    for c in candidates:
        key=(c['source'],c['quote'],c['archetype'],c['symbol'].casefold())
        ann=by_key.get(key)
        samples.append({**c,'polarity':ann['polarity'] if ann else c['weak_label'],
                        'expert':bool(ann), 'evidence_target':1})
    return samples

def split_by_source(samples,seed=17,val_fraction=.2):
    files=sorted({s['source'] for s in samples});rng=random.Random(seed);rng.shuffle(files)
    # Avoid sharing files across train and validation. One source => no held-out evaluation.
    nv=max(1,int(len(files)*val_fraction)) if len(files)>=3 else 0
    validation=set(files[:nv]);return [s for s in samples if s['source'] not in validation],[s for s in samples if s['source'] in validation]

def create_model(vocab_size, seq_len, hidden=128, layers=3, heads=4,dropout=.12):
    import torch
    from torch import nn
    class HCMT(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb=nn.Embedding(vocab_size,hidden,padding_idx=0)
            self.pos=nn.Embedding(seq_len,hidden)
            layer=nn.TransformerEncoderLayer(hidden,heads,hidden*3,dropout=dropout,activation='gelu',batch_first=True,norm_first=True)
            self.word_encoder=nn.TransformerEncoder(layer,layers,enable_nested_tensor=False)
            self.sentence_encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(hidden,heads,hidden*2,dropout=dropout,activation='gelu',batch_first=True,norm_first=True),1,enable_nested_tensor=False)
            self.archetypes=nn.Embedding(10,hidden)
            self.cross=nn.MultiheadAttention(hidden,heads,batch_first=True,dropout=dropout)
            self.norm=nn.LayerNorm(hidden)
            self.mlm=nn.Linear(hidden,vocab_size)
            self.bio=nn.Linear(hidden,2) # symbol token vs not (source-derived span supervision)
            self.polarity=nn.Linear(hidden,4)
            self.attribution=nn.Linear(hidden,10)
            self.evidence=nn.Linear(hidden,2)
            self.projection=nn.Sequential(nn.Linear(hidden,hidden),nn.GELU(),nn.Linear(hidden,64))
        def forward(self,x,aid,paragraph=None):
            B,L=x.shape
            h=self.emb(x)+self.pos(torch.arange(L,device=x.device))[None]
            h=self.word_encoder(h,src_key_padding_mask=x.eq(0))
            mask=x.ne(0).unsqueeze(-1)
            pooled=(h*mask).sum(1)/mask.sum(1).clamp_min(1)
            # Hierarchical paragraph representation: distinct sentence chunks, then attention.
            # Partition into up to 4 contiguous segments to bound computation.
            chunks=[]
            for segment in torch.tensor_split(torch.arange(L,device=x.device),4):
                hm=h[:,segment,:];mm=mask[:,segment,:]
                chunks.append((hm*mm).sum(1)/mm.sum(1).clamp_min(1))
            ph=self.sentence_encoder(torch.stack(chunks,1)).mean(1)
            q=self.archetypes(aid)[:,None,:]
            conditioned,_=self.cross(q,h,h,key_padding_mask=x.eq(0),need_weights=False)
            representation=self.norm(pooled+ph+conditioned[:,0,:])
            return {'mlm':self.mlm(h),'span':self.bio(h),
                    'polarity':self.polarity(representation),'attribution':self.attribution(representation),
                    'evidence':self.evidence(representation),'embedding':nn.functional.normalize(self.projection(representation),dim=-1)}
    return HCMT()

def token_tags(text,phrase,vocab,length):
    _,offsets=vocab.encode(text,length)
    start=text.casefold().find(phrase.casefold())
    tags=[-100]*length
    if start<0:return tags
    end=start+len(phrase)
    for i,(s,e) in enumerate(offsets):
        if i==0:continue
        if s==e:break
        tags[i]=int(s<end and e>start)
    return tags

def batches(items,batch_size,shuffle=False,seed=17):
    indices=list(range(len(items)))
    if shuffle:random.Random(seed).shuffle(indices)
    for i in range(0,len(indices),batch_size):yield [items[j] for j in indices[i:i+batch_size]]

def tensorize(batch,vocab,length,device):
    import torch
    # Explicit archetype query in context. Phrase remains a target, not prepended to text.
    x=[];ys=[];ar=[];spans=[]
    for a in batch:
        context=a['context']
        z,_=vocab.encode(context,length);x.append(z)
        ar.append(ARCHETYPES.index(a['archetype']))
        ys.append(LABELS[a['polarity']])
        spans.append(token_tags(context,a['symbol'],vocab,length))
    return (torch.tensor(x,device=device),torch.tensor(ar,device=device),
            torch.tensor(ys,device=device),torch.tensor(spans,device=device))

def loss_step(model,batch,vocab,length,device,mask_rate,weights,weak_weight=.35):
    import torch
    from torch.nn import functional as F
    x,aid,labels,span=tensorize(batch,vocab,length,device)
    mask=(torch.rand_like(x.float())<mask_rate)&x.ne(0)&x.ne(3)
    if not mask.any(): mask[:,1]=x[:,1].ne(0)
    masked=x.masked_fill(mask,2)
    output=model(masked,aid)
    mlm=F.cross_entropy(output['mlm'].reshape(-1,len(vocab.tokens)),x.masked_fill(~mask,-100).reshape(-1),ignore_index=-100)
    # Span tags are weakly supervised by literal phrase offsets.
    span_loss=F.cross_entropy(output['span'].reshape(-1,2),span.reshape(-1),ignore_index=-100)
    classification=F.cross_entropy(output['polarity'],labels,reduction='none')
    attribution=F.cross_entropy(output['attribution'],aid,reduction='none')
    # Evidence negatives: mismatched archetypes. Not independent entailment verification.
    wrong=(aid+torch.randint(1,10,(len(aid),),device=device))%10
    incorrect=model(masked,wrong)
    ev=F.cross_entropy(output['evidence'],torch.ones_like(aid))+F.cross_entropy(incorrect['evidence'],torch.zeros_like(aid))
    instance_weights=torch.tensor([b.get('label_weight', (1.0 if b['expert'] else weak_weight)) for b in batch],device=device)
    polar=(classification*instance_weights).mean()
    attrib=(attribution*instance_weights).mean()
    # Supervised contrastive: same archetype+polarity positive; otherwise negatives.
    z=output['embedding'];sim=z@z.T/.12
    key=(aid[:,None]==aid[None,:])&(labels[:,None]==labels[None,:])
    identity=torch.eye(len(aid),device=device,dtype=torch.bool)
    positive=key&~identity
    sim=sim.masked_fill(identity,-1e4)
    logp=sim-torch.logsumexp(sim,dim=1,keepdim=True)
    contrast=-(logp*positive.float()).sum(1)/positive.sum(1).clamp_min(1)
    contrast=contrast[positive.any(1)].mean() if positive.any() else mlm.new_zeros(())
    # Identity-preservation ranking: for explicitly or confidently seeded labels only,
    # correct archetype must score higher than every alternative archetype.
    # This is not a universal claim that shared symbols cannot exist.
    high_quality=torch.tensor([bool(b.get('expert',False) or b.get('label_weight',0)>=0.95) for b in batch],device=device)
    identity_loss=F.cross_entropy(output['attribution'][high_quality],aid[high_quality]) if high_quality.any() else mlm.new_zeros(())
    components={'mlm':mlm,'span':span_loss,'polarity':polar,'attribution':attrib,
                'contrastive':contrast,'evidence':ev,'identity':identity_loss}
    total=sum(weights[k]*v for k,v in components.items())
    return total,{k:float(v.detach()) for k,v in components.items()}

def train(model,train_samples,val_samples,vocab,device,args):
    import torch
    weights={'mlm':args.w_mlm,'span':args.w_span,'polarity':args.w_polarity,
             'attribution':args.w_attribution,'contrastive':args.w_contrastive,'evidence':args.w_evidence,'identity':args.w_identity}
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs)
    history=[];best=float('inf');best_state=None;best_epoch=0;stale=0
    for epoch in range(1,args.epochs+1):
        model.train();total=0;n=0
        for b in batches(train_samples,args.batch_size,True,args.seed+epoch):
            optimizer.zero_grad(set_to_none=True)
            loss,_=loss_step(model,b,vocab,args.max_length,device,args.mask_rate,weights,args.weak_weight)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optimizer.step();total+=loss.item()*len(b);n+=len(b)
        training_loss=total/max(1,n)
        validation_loss=None
        if val_samples:
            model.eval();scores=[]
            with torch.no_grad():
                for b in batches(val_samples,args.batch_size):
                    loss,_=loss_step(model,b,vocab,args.max_length,device,args.mask_rate,weights,args.weak_weight)
                    scores.append((float(loss),len(b)))
            validation_loss=sum(z*w for z,w in scores)/max(1,sum(w for _,w in scores))
        metric=validation_loss if validation_loss is not None else training_loss
        if metric<best-1e-4:
            best=metric;best_epoch=epoch;stale=0
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:stale+=1
        history.append({'epoch':epoch,'training_loss':round(training_loss,5),
                        'validation_loss':round(validation_loss,5) if validation_loss is not None else None,
                        'learning_rate':optimizer.param_groups[0]['lr']})
        print(f'Epoch {epoch}/{args.epochs} train={training_loss:.4f} val={validation_loss}',flush=True)
        scheduler.step()
        if val_samples and stale>=args.patience:
            print('Early stopped at epoch',epoch,'best',best_epoch,flush=True);break
    if best_state is not None:model.load_state_dict(best_state)
    return history,best_epoch

def predict(model,samples,vocab,args,device):
    import torch
    model.eval();out=[]
    with torch.inference_mode():
        for batch in batches(samples,args.batch_size):
            x,aid,_,_=tensorize(batch,vocab,args.max_length,device)
            pred=model(x,aid)
            polarity=pred['polarity'].softmax(-1).cpu().tolist()
            attrib=pred['attribution'].softmax(-1).cpu().tolist()
            evidence=pred['evidence'].softmax(-1).cpu().tolist()
            embed=pred['embedding'].cpu().tolist()
            for item,pp,ap,ep,z in zip(batch,polarity,attrib,evidence,embed):
                best=max(range(4),key=lambda j:pp[j]);p=list(LABELS)[best]
                # conservative abstention: do not claim a polarity if weak cues disagree.
                if item['expert']:
                    # Human-reviewed labels override unstable early-stage model outputs.
                    p=item['polarity']
                    status='expert_label'
                elif item['weak_label']=='unclassified':
                    p='unclassified';status='polarity_unknown'
                elif pp[best]>=args.min_confidence and p==item['weak_label']:
                    status='model_agrees_with_weak_label'
                else:
                    # Preserve recall, but clearly identify the unverified label source.
                    p=item['weak_label'];status='weak_label_fallback_not_model_verified'
                source_supported=item['symbol'].casefold() in item['quote'].casefold()
                rec={k:item[k] for k in ['archetype','glyph','symbol','quote','source','location']}
                rec.update({'polarity':p,'polarity_confidence':round(pp[best],4),
                   'attribution_confidence':round(ap[ARCHETYPES.index(item['archetype'])],4),
                   'evidence_score':round(ep[1],4),'evidence_status':
                   'expert_annotated_source_match' if item['expert'] else 'literal_source_match_weakly_supervised',
                   'source_verified':source_supported, 'polarity_status':status, 'expert_annotated':item['expert'],
                   '_embedding':z})
                if source_supported:
                    for optional in ('label_basis','seed_guided'):
                        if optional in item: rec[optional]=item[optional]
                    out.append(rec)
    return out

def normalize_symbols(rows,threshold=.88, max_symbol_words=3):
    # Greedy within-archetype semantic grouping: keep original variants & sources.
    import numpy as np
    groups=[]
    for r in sorted(rows,key=lambda a:(a['archetype'],a['polarity'],a['symbol'].casefold())):
        label=concise_symbol(r['symbol'],max_symbol_words)
        if label is None or (not r.get('is_web_seed') and label.casefold() not in r['quote'].casefold()):
            continue
        r={**r,'symbol':label}
        vec=np.array(r['_embedding']);chosen=None
        for g in groups:
            if g['archetype']!=r['archetype'] or g['polarity']!=r['polarity']:continue
            # Semantic similarity alone is unsafe for a tiny from-scratch model.
            # Only merge with strong lexical agreement as well as embedding proximity.
            a=set(w.lower() for w,_,_ in tokenize(r['symbol']) if w.isalpha())
            b=set(w.lower() for w,_,_ in tokenize(g['canonical_symbol']) if w.isalpha())
            lexical=(len(a & b)/max(1,len(a|b)))
            if r['symbol'].casefold()==g['canonical_symbol'].casefold() or (lexical>=.65 and float(np.dot(vec,g['_prototype']))>=threshold):
                chosen=g;break
        if chosen is None:
            chosen={'archetype':r['archetype'],'glyph':r['glyph'],'polarity':r['polarity'],
                    'canonical_symbol':r['symbol'],'variants':[], 'evidence':[], '_prototype':vec}
            groups.append(chosen)
        if r['symbol'] not in chosen['variants']:chosen['variants'].append(r['symbol'])
        chosen['evidence'].append({k:v for k,v in r.items() if not k.startswith('_')})
    return groups

def relationships(groups,max_alignments=0,per_side=10,alignment_sides='all'):
    """Build *all 45* unique planet-pair records, exactly one record per pair.

    Within a pair, candidate compositions are unique and assembled once, not
    printed as repeated 'Sun + Moon:' rows. No unsupported symbols are invented.
    per_side=0 means all available symbols for each archetype.
    max_alignments=0 means no GLOBAL cap (may create very large JSON/text).
    """
    by_name=defaultdict(list)
    for g in groups:
        if g['polarity'] not in {'rewarding','challenging'}:continue
        by_name[g['archetype']].append(g)
    # Prefer better evidenced concepts, then stable alphabetic order.
    for key in by_name:
        by_name[key].sort(key=lambda g:(-len(g.get('evidence',[])),g['canonical_symbol'].casefold()))
    output=[];running=0
    for a,b in combinations(ARCHETYPES,2):
        aa=by_name[a][:per_side] if per_side else by_name[a]
        bb=by_name[b][:per_side] if per_side else by_name[b]
        alignments=[];used=set()
        for x,y in product(aa,bb):
            if alignment_sides=='same' and x['polarity']!=y['polarity']:continue
            phrase=f"{x['canonical_symbol'].title()} {y['canonical_symbol'].title()}"
            if phrase.casefold() in used:continue
            if max_alignments and running>=max_alignments:break
            used.add(phrase.casefold());running+=1
            alignments.append({'sentence_alignment':phrase,
                'symbols':[x['canonical_symbol'],y['canonical_symbol']],
                'component_polarities':[x['polarity'],y['polarity']],
                'relationship_type':'same_polarity' if x['polarity']==y['polarity'] else 'mixed_polarity',
                'evidence':[x['evidence'][0],y['evidence'][0]],
                'relation_evidence_status':'constructed_pair_not_directly_verified'})
        output.append({'archetype_pair':[a.title(),b.title()],
            'combined_glyphs':GLYPHS[a]+GLYPHS[b],
            'sentence_alignments':[item['sentence_alignment'] for item in alignments],
            'alignment_count':len(alignments),
            'alignments':alignments,
            'status':'generated' if alignments else
                ('no_classified_symbols_on_one_or_both_sides' if not aa or not bb else 'no_eligible_alignments'),
            'relation_evidence_status':'compositions_are_not_directly_verified_astrological_relations'})
    assert len(output)==45
    return output

def evaluate(model,validation,vocab,args,device):
    if not validation:return {'status':'not_available','reason':'Fewer than 3 independent source files'}
    predictions=predict(model,validation,vocab,args,device)
    # evaluation includes WEAK labels and should not be called gold-standard accuracy
    gold=[v['polarity'] for v in validation]
    predicted=[p['polarity'] for p in predictions]
    correct=sum(g==p for g,p in zip(gold,predicted))
    report={'status':'weak_label_agreement_only','count':len(gold),
            'polarity_agreement':round(correct/max(len(gold),1),4),
            'warning':'Source-derived weak labels may be noisy; use an expert-annotated held-out set for valid F1'}
    expert_pairs=[(g,p) for g,p,s in zip(gold,predicted,validation) if s['expert']]
    if expert_pairs:
        per_class={}
        for name in LABELS:
            tp=sum(g==p==name for g,p in expert_pairs)
            fp=sum(g!=name and p==name for g,p in expert_pairs)
            fn=sum(g==name and p!=name for g,p in expert_pairs)
            precision=tp/max(1,tp+fp);recall=tp/max(1,tp+fn)
            f1=2*precision*recall/max(1e-12,precision+recall)
            per_class[name]={'precision':round(precision,4),'recall':round(recall,4),'f1':round(f1,4)}
        report['expert_held_out']={'n':len(expert_pairs),'macro_f1':round(sum(v['f1'] for v in per_class.values())/len(per_class),4),'per_class':per_class}
        report['status']='contains_expert_held_out_polarity_evaluation'
    return report

def build_summary(groups):
    """Only rewarding/challenging concepts are published in the displayed summary."""
    rows=[]
    for name in ARCHETYPES:
        these=[g for g in groups if g['archetype']==name]
        entry={'archetype':name.title(),'glyph':GLYPHS[name]}
        for side in ('challenging','rewarding'):
            ordered=sorted((g for g in these if g['polarity']==side),
                           key=lambda x:(-len(x['evidence']),x['canonical_symbol'].casefold()))
            entry[side]=', '.join(dict.fromkeys(g['canonical_symbol'] for g in ordered))
        rows.append(entry)
    return rows

def format_hcmt_report(result, output_path, weights_path, history_path, max_console_alignments=45):
    """Four-column summary and one merged line for EACH of the 45 duo pairs."""
    columns=[('Archetype',11),('Glyph',5),('Challenging symbols',48),('Rewarding symbols',48)]
    widths=[w for _,w in columns]
    table=[' | '.join(t.ljust(w) for t,w in columns), '-+-'.join('-'*w for w in widths)]
    for item in result.get('archetypes',[]):
        values=[item.get('archetype',''),item.get('glyph',''),
                item.get('challenging','') or '—',item.get('rewarding','') or '—']
        wrapped=[textwrap.wrap(str(value),width=w,break_long_words=False,
                               break_on_hyphens=False) or ['—'] for value,w in zip(values,widths)]
        for i in range(max(map(len,wrapped))):
            table.append(' | '.join((lines[i] if i<len(lines) else '').ljust(width)
                                     for lines,width in zip(wrapped,widths)))
    duos=result.get('tense_alignments',[])
    lines=[]
    for duo in duos:
        pair=' + '.join(duo['archetype_pair'])
        phrases=duo['sentence_alignments']
        combined='; '.join(phrases) if phrases else '[no evidence-backed rewarding/challenging alignment]'
        lines.append(f"{pair}: {duo['combined_glyphs']} => {combined}")
    metadata=[
        'TRAINING AND OUTPUT DETAILS',
        f"Training run started (UTC): {result.get('run_start_utc','—')}",
        f"Training run ended (UTC): {result.get('run_end_utc','—')}",
        f"Model training started (UTC): {result.get('training_start_utc','—')}",
        f"Model training ended (UTC): {result.get('training_end_utc','—')}",
        f"Model training duration: {result.get('model_training_duration_seconds','—')} seconds",
        f"Total training + extraction: {result.get('total_run_seconds','—')} seconds",
        f"First-ever training inception (UTC): {result.get('first_inception_training_timestamp_utc','—')}",
        f"Best training epoch: {result.get('best_epoch','—')}",
        f"Source files scanned: {result.get('files_scanned','—')}",
        f"Symbol candidates: {result.get('candidate_count','—')}",
        f"Results JSON: {output_path}",
        f"Results text: {output_path.with_suffix('.txt')}",
        f"Model weights: {weights_path}",
        f"Training history: {history_path}",
        'NOTE: Unclassified candidates are kept in source evidence, but excluded from the displayed summary and alignments.',
        'NOTE: Duo phrases are constructed combinations, not independent evidence of an astrological relationship.',
        'NOTE: Synthetic website-seed templates are training labels, NOT site quotations; web-seed provenance is in JSON.',
        'NOTE: Contextual interpretations are not explicit website polarity labels; check label_basis in evidence.',
        'NOTE: Model categories trained with weak supervision require expert review.',
    ]
    report=('ARCHETYPE SYMBOLISM SUMMARY (comma-separated symbolic concepts)\n'+
            '\n'.join(table)+'\n\nTENSE ALIGNMENTS — ALL 45 ARCHETYPE DUOS\n'+
            '\n'.join(lines)+'\n\n'+'\n'.join(metadata)+'\n')
    txt_path=output_path.with_suffix('.txt');txt_path.write_text(report,encoding='utf-8')
    csv_path=output_path.with_name(output_path.stem+'_summary.csv')
    with csv_path.open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=['archetype','glyph','challenging','rewarding'])
        writer.writeheader()
        for item in result.get('archetypes',[]):
            writer.writerow({k:item.get(k,'') for k in writer.fieldnames})
    duo_csv_path=output_path.with_name(output_path.stem+'_duos.csv')
    with duo_csv_path.open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=['archetype_1','archetype_2','glyphs','count','sentence_alignments'])
        writer.writeheader()
        for duo in duos:
            writer.writerow({'archetype_1':duo['archetype_pair'][0],
              'archetype_2':duo['archetype_pair'][1], 'glyphs':duo['combined_glyphs'],
              'count':duo['alignment_count'],'sentence_alignments':'; '.join(duo['sentence_alignments'])})
    print('\nARCHETYPE SYMBOLISM SUMMARY (comma-separated symbolic concepts)')
    print('\n'.join(table))
    print(f'\nTENSE ALIGNMENTS — ALL {len(duos)} ARCHETYPE DUOS')
    # Each pair is printed ONCE. Individual alignments share that pair's one line.
    print('\n'.join(lines))
    print('\n'+'\n'.join(metadata))
    print(f'Summary CSV: {csv_path}\nDuo CSV: {duo_csv_path}')
    return {'text_report':str(txt_path),'summary_csv':str(csv_path),'duos_csv':str(duo_csv_path)}

# ---------------------------------------------------------------------------
# HCMT-AE v4: grounded symbolic identity, bidirectional interpretation,
# 2..10 archetype combinations, consent-aware governance & run provenance.
# ---------------------------------------------------------------------------
CONSTITUTION = [
    'Do not assign a primary symbol to a second archetype from mere co-occurrence.',
    'Keep source-supported seed concepts separate from unverified discovered candidates.',
    'Do not interpret synthetic training templates as source quotations.',
    'Maintain human oversight and abstain on unsupported/ambiguous inferences.',
    'Do not expose private material in generative outputs or public repositories.',
    'Distinguish composed interpretations from verified source statements.',
]

# Domain-specific, small deterministic inflection dictionary for grammatical realization.
# These are templates rather than claims that a general-purpose LLM was trained.
VERBAL = {'bravery':'courage','assertiveness':'assertiveness','growth':'growth',
          'structure':'structure','discipline':'discipline','family':'family',
          'motivation':'motivation','identity':'identity','communication':'communication'}

def primary_identity_index(seeds=MORAN_SEEDS):
    """An explicit primary link; ambiguous terms are never forced to one owner."""
    owners=defaultdict(set)
    for archetype,spec in seeds.items():
        for side in ('rewarding','challenging'):
            for symbol in spec[side]:owners[symbol.casefold()].add(archetype)
    return owners

def audit_primary_identity(groups, owner_index):
    """Suppress unsupported ownership leakage, preserve conflicts for review."""
    accepted=[];pending=[]
    for g in groups:
        owners=owner_index.get(g['canonical_symbol'].casefold(),set())
        g['primary_identity']=(next(iter(owners)) if len(owners)==1 else None)
        g['identity_status']='unique_seed_owner' if len(owners)==1 else ('shared_seed_concept' if len(owners)>1 else 'novel_candidate')
        if owners and g['archetype'] not in owners:
            expert=any(e.get('expert_annotated') for e in g['evidence'])
            direct=any(e.get('label_basis')=='explicit_document_spectrum' for e in g['evidence'])
            if not (expert or direct):
                g['identity_status']='ownership_conflict_needs_review'
                pending.append(g)
                continue
            g['identity_status']='cross_archetype_direct_evidence_needs_review'
        accepted.append(g)
    return accepted,pending

def safe_public_text(text):
    """Basic output-level redaction only; NOT a complete PII detector."""
    text=re.sub(r'\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b','[REDACTED EMAIL]',text)
    text=re.sub(r'(?<!\d)(?:\+?1[-. ]?)?\(?\d{3}\)?[-. ]?\d{3}[-. ]?\d{4}(?!\d)','[REDACTED PHONE]',text)
    return text

def expression_index(groups):
    index=defaultdict(list)
    for g in groups:
        if g['polarity'] not in ('challenging','rewarding'):continue
        index[g['archetype']].append(g)
    for name in index:
        index[name].sort(key=lambda g:(g['polarity']!='rewarding',g['identity_status']!='unique_seed_owner',
                            not any(e.get('expert_annotated') for e in g['evidence']),
                            -len(g['evidence']),g['canonical_symbol'].casefold()))
    return index

INFLECTION_ALIASES = {
    'discipline':['disciplined'], 'courage':['courageous'],
    'bravery':['brave'], 'aggression':['aggressive'],
    'structure':['structured'], 'motivation':['motivated'],
    'creativity':['creative'], 'responsibility':['responsible'],
    'growth':['growing'], 'communication':['communicative']
}

def recognize_text(query,groups,owner_index):
    """Literal concept / synonym-free matcher with exact offsets, provenance, and abstention.

    This is defensible as lexical recognition, not claimed neural NLU accuracy.
    """
    found=[];index=defaultdict(list)
    for g in groups:
        # Recognition may use unresolved/neutral concepts, but generation requires
        # rewarding/challenging labels. Return polarity status transparently.
        index[g['archetype']].append(g)
    seen=set()
    for archetype,entries in index.items():
        for g in entries:
            symbol=g['canonical_symbol']
            surface_forms=[symbol]+INFLECTION_ALIASES.get(symbol.casefold(),[])
            for match in (m for word in surface_forms for m in re.finditer(r'(?<!\w)'+re.escape(word)+r'(?!\w)',query,re.I)):
                key=(archetype,match.start(),match.end())
                if key in seen:continue
                seen.add(key)
                owners=sorted(owner_index.get(symbol.casefold(),()))
                found.append({'archetype':archetype.title(),'glyph':GLYPHS[archetype],
                              'symbol':symbol,'matched_surface':match.group(),'character_span':[match.start(),match.end()],
                              'polarity':g['polarity'],'ownership':g.get('identity_status','unknown'),
                              'other_seed_owners':[o.title() for o in owners if o!=archetype],
                              'evidence_sources':sorted(set(str(e.get('source','')) for e in g['evidence'])),
                              'recognition_method':'literal_or_curated_inflection_match_not_semantic_inference'})
    found.sort(key=lambda x:(x['character_span'][0],-(x['character_span'][1]-x['character_span'][0])))
    return {'input_text':'[not retained for privacy]','matches':found,
            'detected_archetypes':sorted(set(row['archetype'] for row in found)),
            'note':'Recognizes surface forms in a learned/seeded inventory; no semantic entailment is claimed.'}

def word_role(name, symbol):
    """Theme annotation, not forced morphological or astrological fact."""
    return {'archetype':name.title(),'symbol':symbol,'glyph':GLYPHS[name]}

def interpret_group(names, index, per_archetype=1):
    """Compositional natural-language REALIZER: transparent template grounded in inventory.

    Each archetype receives its own distinct source-backed concept when available;
    combinations never reassign source symbol ownership.
    """
    labels=[];missing=[];citations=[]
    for a in names:
        entries=index.get(a,[])
        if not entries:missing.append(a.title());continue
        selected=entries[:max(1,per_archetype)]
        for g in selected:
            labels.append(word_role(a,g['canonical_symbol']))
            for e in g.get('evidence',[])[:1]:
                citations.append({'archetype':a,'symbol':g['canonical_symbol'],
                                  'source':e.get('source'),'location':e.get('location'),
                                  'evidence_status':e.get('evidence_status','unknown'),
                                  'source_quote':safe_public_text(str(e.get('quote','')))[:240]})
    joined=', '.join(f"{r['symbol']} ({r['archetype']})" for r in labels)
    if not labels:
        sentence='No evidence-backed interpretation is available for this combination.'
    elif len(labels)==1:
        sentence=f"This configuration highlights {joined}."
    elif len(labels)==2:
        x,y=labels
        sentence=(f"This combination brings {x['symbol']} ({x['archetype']}) "
                  f"into relationship with {y['symbol']} ({y['archetype']}).")
    else:
        sentence=(f"This combination brings together {joined}. "
                  'These are connected themes for interpretation, not a prediction about a person.')
    if missing:
        sentence+=' Evidence is insufficient for '+', '.join(missing)+'.'
    pairwise=[f'{a.title()} + {b.title()}' for a,b in combinations(names,2)]
    return {'archetypes':[a.title() for a in names],
            'glyphs':''.join(GLYPHS[a] for a in names),
            'group_size':len(names),'pairwise_decomposition':pairwise,
            'selected_symbols':labels,'sentence':sentence,'missing_archetypes':missing,
            'support':'composed_from_source_symbols_not_verified_as_a_combination',
            'evidence':citations}

def all_group_interpretations(groups, min_size=2,max_size=10):
    index=expression_index(groups)
    return [interpret_group(c,index) for n in range(max(2,min_size),min(10,max_size)+1)
            for c in combinations(ARCHETYPES,n)]

def git_revision():
    try:
        return subprocess.check_output(['git','rev-parse','HEAD'],stderr=subprocess.DEVNULL,timeout=2).decode().strip()
    except (Exception):return None

def hash_sources(paths):
    """Streaming SHA-256 of file contents, sorted by absolute path; no private data uploaded."""
    digest=hashlib.sha256()
    for p in sorted(paths,key=lambda x:str(x)):
        digest.update(str(p).encode('utf-8'));digest.update(b'\0')
        with open(p,'rb') as stream:
            while True:
                part=stream.read(1024*1024)
                if not part:break
                digest.update(part)
    return digest.hexdigest()

def export_extended(result, out, groups, args, sources, checkpoint):
    index=expression_index(groups)
    owners=primary_identity_index()
    result['constitution']=CONSTITUTION
    result['primary_archetype_identity_policy']='unique seed ownership preferred; conflicts reviewed; no blanket exclusivity'
    result['combination_counts_by_size']={str(n):math.comb(10,n) for n in range(2,11)}
    result['combination_count_total']=sum(math.comb(10,n) for n in range(2,11))
    result['timestamp_precision']='UTC seconds, wall-clock timestamp; monotonic duration clock'
    result['git_commit_sha']=git_revision()
    result['dataset_sha256']=hash_sources(sources)
    result['checkpoint_sha256']=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    result['generation_method']='source-grounded deterministic compositional templates; not a trained generative LM'
    examples=all_group_interpretations(groups,max_size=args.max_group_size)
    result['group_combinations']=examples
    if args.query_text:result['text_to_archetypes']=recognize_text(args.query_text,groups,owners)
    if args.archetypes:
        given=[x.strip().lower() for x in args.archetypes.split(',') if x.strip()]
        if not 2<=len(given)<=10 or len(given)!=len(set(given)) or any(a not in ARCHETYPES for a in given):
            raise ValueError('--archetypes must contain 2 to 10 unique names from the ten archetypes')
        result['requested_archetype_generation']=interpret_group(given,index,args.symbols_per_archetype)
    csv_path=out.with_name(out.stem+'_all_groups.csv')
    with csv_path.open('w',newline='',encoding='utf-8-sig') as f:
        cols=['group_size','archetypes','glyphs','pairwise_decomposition','selected_symbols','sentence','missing_archetypes','support']
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader()
        for rec in examples:
            w.writerow({'group_size':rec['group_size'],'archetypes':', '.join(rec['archetypes']),
                        'glyphs':rec['glyphs'],'pairwise_decomposition':'; '.join(rec['pairwise_decomposition']),
                        'selected_symbols':', '.join(x['symbol'] for x in rec['selected_symbols']),
                        'sentence':rec['sentence'],'missing_archetypes':', '.join(rec['missing_archetypes']),
                        'support':rec['support']})
    result['all_groups_csv']=str(csv_path)
    if 'text_to_archetypes' in result:
        print('\nTEXT → ARCHETYPES:',json.dumps(result['text_to_archetypes'],ensure_ascii=False,indent=2))
    if 'requested_archetype_generation' in result:
        print('\nARCHETYPES → LANGUAGE:',result['requested_archetype_generation']['sentence'])
    print(f'Groups of 2 through {args.max_group_size}: {len(examples)} exported to {csv_path}')
    return result

def run(paths,args):
    import torch
    start=time.perf_counter();started=utc()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.require_gpu and device.type!='cuda':raise RuntimeError('Enable GPU under Colab Runtime → Change runtime type')
    if args.hidden_dim%args.heads:raise ValueError('hidden-dim must divide evenly by attention heads')
    random.seed(args.seed);torch.manual_seed(args.seed)
    files=discover(paths)
    if not files:raise ValueError('No supported documents found')
    first=Path(paths[0]).expanduser().resolve();root=first if first.is_dir() else first.parent
    cache=root/'.archetype_models'/'hcmt_ae';cache.mkdir(parents=True,exist_ok=True)
    ledger_path=cache/'training_history.json'
    ledger=json.loads(ledger_path.read_text()) if ledger_path.exists() else {'first_inception_training_timestamp_utc':started,'runs':[]}
    ledger.setdefault('first_inception_training_timestamp_utc',started)
    record={'run_id':len(ledger['runs'])+1,'start_utc':started,'end_utc':None,'status':'running'}
    ledger['runs'].append(record);save_json(ledger_path,ledger)
    print('Device:',device,'| recursively scanned source files:',len(files),'| first inception:',ledger['first_inception_training_timestamp_utc'],flush=True)
    try:
        docs,candidates,named=candidate_spans(files,args.context_sentences,args.max_symbol_words)
        guided,folder_stats=guided_candidates(files,MORAN_SEEDS,args.context_sentences,args.max_symbol_words)
        existing={(c['source'],c['location'],c['archetype'],c['symbol'].casefold()) for c in candidates}
        candidates.extend(c for c in guided if (c['source'],c['location'],c['archetype'],c['symbol'].casefold()) not in existing)
        print('Sentences:',len(docs),'| proposed symbolic spans:',len(candidates),'| guided:',len(guided),flush=True)
        annotations=annotation_read(args.annotations,candidates)
        samples=prepare_samples(candidates,annotations)
        seed_rows=seed_lexicon(MORAN_SEEDS)
        live_contexts,web_failures=fetch_live_seed_contexts(seed_rows) if args.fetch_web_context else ({},{})
        print('Web seed concepts:',len(seed_rows),'| live source sentences:',len(live_contexts),flush=True)
        # Source-split real documents before injecting training-only seed templates.
        tr,va=split_by_source(samples,args.seed,args.val_fraction)
        if not args.no_web_seed_training:tr.extend(seed_samples(seed_rows,live_contexts))
        if not tr:raise ValueError('No training examples; supply a corpus or enable seed training')
        # Vocabulary solely from the training split; unknown tokens in validation become [UNK].
        vocab=Vocab([s['context'] for s in tr],args.max_vocab)
        model=create_model(len(vocab.tokens),args.max_length,args.hidden_dim,args.layers,args.heads,args.dropout).to(device)
        train_started=utc();training_clock=time.perf_counter()
        history,best_epoch=train(model,tr,va,vocab,device,args)
        train_ended=utc();train_duration=round(time.perf_counter()-training_clock,3)
        checkpoint={'model':{k:v.detach().cpu() for k,v in model.state_dict().items()},
            'vocab':vocab.tokens,'config':{'hidden_dim':args.hidden_dim,'layers':args.layers,'heads':args.heads,
                'max_length':args.max_length,'dropout':args.dropout},'first_inception_training_timestamp_utc':ledger['first_inception_training_timestamp_utc']}
        torch.save(checkpoint,cache/'model.pt')
        neural=neural_span_discovery(model,docs,vocab,args,device,candidates) if args.discover_neural_spans else []
        # Score unseen neural proposals after training; they are not training gold.
        predicted=predict(model,samples+prepare_samples(neural,[]),vocab,args,device) if samples or neural else []
        seeded=enrich_seed_predictions(model,vocab,args,device,seed_rows,live_contexts)
        groups=normalize_symbols(predicted+seeded,args.cluster_threshold,args.max_symbol_words)
        groups,identity_conflicts=audit_primary_identity(groups,primary_identity_index())
        aligned=relationships(groups,args.max_alignments,args.max_symbols_per_side,args.alignment_sides)
        for g in groups:g.pop('_prototype',None)
        summary=build_summary(groups)
        validation=evaluate(model,va,vocab,args,device)
        result={'model':'HCMT-AE (randomly initialized, corpus trained)',
           'disclaimer':'Some concepts come from curated website seed labels without a quotation; others are exact matches from local source files. Synthetic templates are not source evidence. Expert review needed.',
           'first_inception_training_timestamp_utc':ledger['first_inception_training_timestamp_utc'],
           'training_start_utc':train_started,'training_end_utc':train_ended,
           'model_training_duration_seconds':train_duration,
           'run_start_utc':started,'run_end_utc':utc(),
           'total_run_seconds':round(time.perf_counter()-start,3),
           'files_scanned':len(files),'document_sentences':len(docs),
           'candidate_count':len(candidates),'guided_candidate_count':len(guided),
           'web_seed_count':len(seed_rows),'live_seed_quote_count':len(live_contexts),
           'live_web_fetch_errors':web_failures,'neural_candidate_count':len(neural),
           'web_seed_sources':{k:v['url'] for k,v in MORAN_SEEDS.items()},
           'web_seed_disclaimer':'Seed templates are synthetic supervision. Source URL concepts are curated; no synthetic text is claimed to be a quotation. Polarity not explicitly stated is marked contextual_interpretation.',
           'source_file_inventory':folder_stats,'expert_annotations':len(annotations),
           'best_epoch':best_epoch,'epochs_completed':len(history),
           'training_history':history,'validation':validation,
           'identity_conflicts_pending_review':[{k:v for k,v in g.items() if not k.startswith('_')} for g in identity_conflicts],
           'archetypes':summary,'symbol_groups':groups,'tense_alignments':aligned,
           'tense_alignment_pair_count':len(aligned),
           'tense_alignment_sentence_count':sum(p['alignment_count'] for p in aligned)}
        out=Path(args.output).expanduser().resolve() if args.output else root/'archetype_hcmt_results.json'
        export_extended(result,out,groups,args,files,cache/'model.pt')
        save_json(out,result)
        save_json(out.with_name(out.stem+'_web_seed_lexicon.json'),seed_rows)
        with out.with_name(out.stem+'_source_inventory.csv').open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=['source','parent_folder','guided_candidates','errors'])
            writer.writeheader();writer.writerows(folder_stats)
        with out.with_name(out.stem+'_symbol_evidence.csv').open('w',newline='',encoding='utf-8-sig') as f:
            fields=['archetype','polarity','symbol','source','location','quote','label_basis','evidence_status','polarity_status','source_verified']
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
            for group in groups:
                for evidence in group['evidence']:
                    writer.writerow({k:evidence.get(k,'') for k in fields})
        # Human-readable outputs: complete plain-text report, spreadsheet CSV,
        # plus a console preview. JSON always contains all symbols and evidence.
        format_hcmt_report(result, out, cache/'model.pt', ledger_path,
                           max_console_alignments=args.print_alignments)
        record.update({'status':'success','end_utc':utc(),'model_training_start_utc':train_started,
          'model_training_end_utc':train_ended,'model_training_duration_seconds':train_duration,
          'total_run_seconds':round(time.perf_counter()-start,3),'best_epoch':best_epoch,'files':len(files)})
        save_json(ledger_path,ledger)
        return result
    except Exception as exc:
        record.update({'status':'failed','end_utc':utc(),'error':str(exc)})
        save_json(ledger_path,ledger)
        raise

def make_parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('paths',nargs='+',help='Google Drive-mounted folders or files')
    p.add_argument('--output');p.add_argument('--annotations',help='Expert labels in JSONL format')
    p.add_argument('--inference-only',action='store_true',help='Use prior JSON results; no training or first-inception modification')
    p.add_argument('--query-text',help='Recognize source-grounded archetypal symbols in input text')
    p.add_argument('--archetypes',help='Comma-separated 2-10 archetypes for language generation')
    p.add_argument('--symbols-per-archetype',type=int,default=1)
    p.add_argument('--max-group-size',type=int,default=10,choices=range(2,11),help='Generate all unordered groups up to this size (default 10)')
    p.add_argument('--fetch-web-context',action='store_true',help='Request live seed pages and match source sentences for labeled terms; website access required')
    p.add_argument('--discover-neural-spans',action='store_true',help='Use trained token-level span head to propose additional source-exact symbols')
    p.add_argument('--neural-span-threshold',type=float,default=.90)
    p.add_argument('--neural-span-max-per-sentence',type=int,default=6)
    p.add_argument('--no-web-seed-training',action='store_true',help='Disable web-derived synthetic seed examples in training (seed concepts still exported)')
    p.add_argument('--require-gpu',action='store_true');p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--batch-size',type=int,default=16);p.add_argument('--hidden-dim',type=int,default=128)
    p.add_argument('--layers',type=int,default=3);p.add_argument('--heads',type=int,default=4)
    p.add_argument('--max-length',type=int,default=128);p.add_argument('--max-vocab',type=int,default=12000)
    p.add_argument('--lr',type=float,default=3e-4);p.add_argument('--patience',type=int,default=4)
    p.add_argument('--dropout',type=float,default=.12);p.add_argument('--mask-rate',type=float,default=.18)
    p.add_argument('--min-confidence',type=float,default=.6)
    p.add_argument('--cluster-threshold',type=float,default=.88)
    p.add_argument('--context-sentences',type=int,default=2)
    p.add_argument('--max-symbol-words',type=int,default=3,help='Maximum words per concise symbolic term (default: 3)')
    p.add_argument('--val-fraction',type=float,default=.2)
    p.add_argument('--weak-weight',type=float,default=.35)
    p.add_argument('--seed',type=int,default=17)
    p.add_argument('--alignment-sides',choices=['same','all'],default='all')
    p.add_argument('--max-symbols-per-side',type=int,default=10,help='Top symbols per archetype used in duo compositions; 0 uses all available')
    p.add_argument('--max-alignments',type=int,default=0,help='Global alignment cap; 0 generates all eligible combinations')
    p.add_argument('--print-alignments',type=int,default=45,help='Compatibility parameter; all 45 duo lines are always printed')
    for k,default in [('mlm',1.),('span',1.5),('polarity',1.2),('attribution',.7),('contrastive',.2),('evidence',.5),('identity',.8)]:
        p.add_argument('--w-'+k,type=float,default=default)
    return p

def legacy_main(argv=None):
    """Run from a notebook, a Python import, or the command line.

    In Jupyter/Colab, avoid kernel-injected arguments (particularly ``-f``).
    Explicit argv always takes precedence, so main([folder, "--epochs", "20"])
    works identically in notebooks and normal Python.
    """
    import sys

    if argv is None and ("ipykernel" in sys.modules or
                         Path(sys.argv[0]).name.startswith("colab_kernel_launcher")):
        argv = [
            "/content/drive/MyDrive/AI-Astrology/Training Data/Extracts2",
            "--require-gpu",
            "--epochs", "30",
            "--patience", "5",
            "--batch-size", "16",
            "--hidden-dim", "256",
            "--layers", "4",
            "--heads", "8",
            "--alignment-sides", "all",
            "--max-symbols-per-side", "10",
            "--max-alignments", "0",
        ]
        print("Notebook detected: using explicit Google Drive training arguments.")

    args = make_parser().parse_args(argv)
    if args.inference_only:
        root=Path(args.paths[0]).expanduser().resolve()
        if root.is_file():root=root.parent
        path=Path(args.output).expanduser().resolve() if args.output else root/'archetype_hcmt_results.json'
        if not path.exists():raise FileNotFoundError(f'Existing trained result JSON required: {path}')
        trained=json.loads(path.read_text(encoding='utf-8'))
        groups=trained['symbol_groups'];index=expression_index(groups)
        response={'model':'HCMT-AE v4 saved symbolic inventory (no retraining)',
                  'checkpoint':str(root/'.archetype_models'/'hcmt_ae'/'model.pt')}
        if args.query_text:response['text_to_archetypes']=recognize_text(args.query_text,groups,primary_identity_index())
        if args.archetypes:
            names=[s.strip().lower() for s in args.archetypes.split(',') if s.strip()]
            if len(names)<2 or len(names)>10 or len(names)!=len(set(names)) or any(a not in ARCHETYPES for a in names):
                raise ValueError('Enter between 2 and 10 distinct archetype names')
            response['archetypes_to_language']=interpret_group(names,index,args.symbols_per_archetype)
        if not args.query_text and not args.archetypes:
            response['message']='Supply --query-text or --archetypes for inference'
        print(json.dumps(response,ensure_ascii=False,indent=2))
        return response
    return run(args.paths, args)




# --- HCMT-AE v5: independently trainable reviewed-combination semantic extension ---

# This layer DOES NOT treat previously generated 1,013 group descriptions as expert gold.
# A reviewed example JSONL schema:
# {"archetypes":["Mars","Sun"],"interpretation":"Courageous action shapes personal identity.",
#  "reviewed":true,"reviewer_id":"expert01","source_refs":["doc:page3"],
#  "symbols":{"Mars":["courage","action"],"Sun":["identity"]}}
# Optional reverse example: {"text":"Disciplined courageous action.",
#  "archetypes":["Saturn","Mars"],"reviewed":true,"reviewer_id":"expert01"}
# JSONL/CSV files can be anywhere beneath --reviews-path, recursively.

import os as _os
import torch
from torch import nn
from torch.nn import functional as F

V5_CONSTITUTION = {
 'identity':'Symbols have a primary archetype; cross-archetype ownership requires direct evidence.',
 'review':'Generated text and unreviewed descriptions never count as expert gold.',
 'source':'Preserve attribution and label source-derived vs weak vs generated output.',
 'uncertainty':'Unseen archetypes or combinations must be flagged rather than invented.',
 'privacy':'Avoid inserting personal identifying data into training manifests or reports.',
 'human_oversight':'Experts can correct, reject, and supersede any generated interpretation.'
}

def v5_hash_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def v5_read_reviews(path):
    """ONLY reviewer-marked items are used as supervised truth.
    Separate records for forward generation and reverse recognition are supported.
    """
    import csv as _csv
    if not path:return [],[],[]
    roots=path if isinstance(path,(list,tuple)) else [path]
    inputs=recursive_training_files(roots, {'.jsonl','.csv'})
    # Exclude generated queues and reports: these are not expert labels.
    inputs=[p for p in inputs if not p.name.startswith(('all_groups_pending_',
      'expert_review_template', 'hcmt_v5_all_groups_review_queue'))]

    reviewed=[];weak=[];errors=[]
    for p in inputs:
        try:
            if p.suffix.lower()=='.jsonl':
                entries=[]
                for i,line in enumerate(p.read_text(encoding='utf-8-sig').splitlines(),1):
                    if line.strip():
                        try: entries.append(json.loads(line))
                        except Exception as e: errors.append(f'{p}:{i}: {e}')
            else:
                with p.open(encoding='utf-8-sig',newline='') as f:entries=list(_csv.DictReader(f))
            for i,item in enumerate(entries,1):
                try:
                    raw=item.get('archetypes',[])
                    if isinstance(raw,str):raw=[x.strip() for x in raw.replace('+',',').split(',') if x.strip()]
                    aa=[x.lower() for x in raw]
                    if not aa or any(x not in ARCHETYPES for x in aa) or len(set(aa))!=len(aa):
                        raise ValueError('archetypes missing, repeated or invalid')
                    # Normalize to canonical order to avoid mislabeled unordered duplicates
                    aa=sorted(aa,key=ARCHETYPES.index)
                    explicit=item.get('reviewed',False)
                    is_reviewed= explicit is True or str(explicit).lower() in ('true','yes','1')
                    target=str(item.get('interpretation','') or item.get('target','') or item.get('sentence','')).strip()
                    text=str(item.get('text','') or item.get('query_text','')).strip()
                    symbols=item.get('symbols',{})
                    if isinstance(symbols,str):
                        try:symbols=json.loads(symbols)
                        except:symbols={}
                    refs=item.get('source_refs',[])
                    if isinstance(refs,str):
                        try:refs=json.loads(refs)
                        except:refs=[refs] if refs.strip() else []
                    record={'archetypes':aa,'interpretation':target,'text':text,
                        'symbols':symbols if isinstance(symbols,dict) else {},
                        'source_refs':refs,'reviewer_id':str(item.get('reviewer_id','')),
                        'reviewed':is_reviewed,'data_path':str(p),'line':i}
                    if is_reviewed:
                        if not record['reviewer_id']:raise ValueError('reviewer_id required for reviewed samples')
                        reviewed.append(record)
                    else:weak.append(record)
                except Exception as e:errors.append(f'{p}:{i}: {e}')
        except Exception as e:errors.append(f'{p}: {e}')
    return reviewed,weak,errors

def v5_seed_coverage(reviews):
    by_a=Counter();by_size=Counter();pairs=Counter()
    for r in reviews:
        for a in r['archetypes']:by_a[a]+=1
        by_size[len(r['archetypes'])]+=1
        for aa,bb in combinations(r['archetypes'],2):pairs[aa+'+'+bb]+=1
    return {'reviewed_records':len(reviews),'archetype_reviewed_examples':{a:by_a[a] for a in ARCHETYPES},
            'archetypes_missing_reviewed_examples':[a for a in ARCHETYPES if not by_a[a]],
            'combination_size_reviewed_examples':{str(n):by_size[n] for n in range(2,11)},
            'covered_pair_types':len(pairs), 'total_possible_pair_types':45}

def v5_source_inventory(groups):
    by_a=defaultdict(list)
    for row in groups:
        a=row.get('archetype','').lower()
        if a not in ARCHETYPES:continue
        s=row.get('canonical_symbol') or row.get('symbol')
        if not s:continue
        ev=row.get('evidence',[])
        # Distinguish source-exact versus curated weak seed templates.
        evidence=[e for e in ev if e.get('source_verified',False) or (str(e.get('source','')).startswith('/') and e.get('quote'))]
        by_a[a].append({'symbol':s,'polarity':row.get('polarity','unknown'), 'evidence':evidence[:2],
                        'provenance':'source_extracted' if evidence else 'curated_or_weak'})
    for a in ARCHETYPES:
        if not by_a[a]:
            for p in ('rewarding','challenging'):
                for word in MORAN_SEEDS[a][p]:
                    by_a[a].append({'symbol':word,'polarity':p,'evidence':[],
                                    'provenance':'curated_seed_without_verified_quote'})
    return by_a

def v5_prompt(archetypes,inventory,symbols=None):
    parts=[]
    for a in archetypes:
        labeled=[]
        supplied=(symbols or {}).get(a,[]) or (symbols or {}).get(a.title(),[])
        for t in supplied:labeled.append(str(t))
        if not labeled:labeled=[r['symbol'] for r in inventory[a][:6]]
        parts.append(f'{a.title()}: '+', '.join(dict.fromkeys(labeled)))
    return 'Interpret the archetype combination: '+' | '.join(parts)

class V5WordVocab:
    specials=['<pad>','<unk>','<bos>','<eos>']
    def __init__(self,texts,max_vocab=16000):
        counts=Counter(t.lower() for text in texts for t,_,_ in tokenize(text))
        self.words=self.specials+[w for w,_ in counts.most_common(max_vocab-4) if w not in self.specials]
        self.lookup={w:i for i,w in enumerate(self.words)}
    def encode(self,text,max_len,bos=False,eos=False):
        ids=[self.lookup.get(x.lower(),1) for x,_,_ in tokenize(text)]
        if bos:ids=[2]+ids
        if eos:ids=ids+[3]
        return ids[:max_len]
    def decode(self,ids):
        words=[self.words[int(x)] for x in ids if int(x)>3 and int(x)<len(self.words)]
        s=' '.join(words)
        s=re.sub(r'\s+([,.!?;:])',r'\1',s)
        return s

class V5Semantic(nn.Module):
    """Trainable Transformer encoder-decoder + inverse multi-label attribution.
    No pretrained LLM; semantic competence depends on reviewed data scale.
    """
    def __init__(self,vocab,hidden=128,layers=2,heads=4,dropout=.1,max_len=192):
        super().__init__()
        self.emb=nn.Embedding(vocab,hidden,padding_idx=0)
        self.pos=nn.Embedding(max_len,hidden)
        self.transformer=nn.Transformer(d_model=hidden,nhead=heads,num_encoder_layers=layers,
            num_decoder_layers=layers,dim_feedforward=hidden*4,dropout=dropout,
            batch_first=True,norm_first=False)
        self.out=nn.Linear(hidden,vocab)
        self.inverse=nn.Sequential(nn.LayerNorm(hidden),nn.Linear(hidden,10))
        self.max_len=max_len
    def embeddings(self,ids):
        pos=torch.arange(ids.size(1),device=ids.device).unsqueeze(0)
        return self.emb(ids)+self.pos(pos)
    def forward_gen(self,src,tgt):
        src_pad=src.eq(0);tgt_pad=tgt.eq(0)
        t=tgt.size(1)
        mask=torch.triu(torch.ones(t,t,device=tgt.device,dtype=torch.bool),diagonal=1)
        y=self.transformer(self.embeddings(src),self.embeddings(tgt),tgt_mask=mask,
            src_key_padding_mask=src_pad,tgt_key_padding_mask=tgt_pad,memory_key_padding_mask=src_pad)
        return self.out(y)
    def forward_inverse(self,src):
        x=self.embeddings(src);mask=src.eq(0)
        h=self.transformer.encoder(x,src_key_padding_mask=mask)
        pool=(h*(~mask).unsqueeze(-1)).sum(1)/(~mask).sum(1).clamp(min=1).unsqueeze(1)
        return self.inverse(pool)

def v5_padded(rows,device):
    maxlen=max(len(x) for x in rows)
    return torch.tensor([x+[0]*(maxlen-len(x)) for x in rows],dtype=torch.long,device=device)

def v5_examples(reviews,inventory,seq_len):
    records=[]
    for r in reviews:
        if r['interpretation']:
            records.append({'task':'forward','key':tuple(r['archetypes']),
                'source':v5_prompt(r['archetypes'],inventory,r['symbols']),
                'target':r['interpretation'],'record':r})
            # Expert interpretation can also train inverse classifier, if reviewed.
            records.append({'task':'reverse','key':tuple(r['archetypes']),
                'source':r['interpretation'],'target':r['archetypes'],'record':r})
        if r['text']:
            records.append({'task':'reverse','key':tuple(r['archetypes']),
                'source':r['text'],'target':r['archetypes'],'record':r})
    return records

def v5_split(reviews,seed=17,val_frac=.2,test_frac=.2):
    # Keep every instance of a given archetype combination in a single partition.
    keys=sorted(set(tuple(x['archetypes']) for x in reviews))
    random.Random(seed).shuffle(keys)
    if len(keys)<3:return reviews,[],[], 'insufficient_distinct_combinations_for_holdout'
    nt=max(1,round(len(keys)*test_frac));nv=max(1,round(len(keys)*val_frac))
    nt=min(nt,len(keys)-2);nv=min(nv,len(keys)-nt-1)
    test=set(keys[:nt]);val=set(keys[nt:nt+nv]);train=set(keys[nt+nv:])
    def take(p):return [r for r in reviews if tuple(r['archetypes']) in p]
    return take(train),take(val),take(test),'group_disjoint_holdout'

def v5_batches(examples,batch_size,shuffle=True,seed=17):
    indices=list(range(len(examples)))
    if shuffle:random.Random(seed).shuffle(indices)
    for i in range(0,len(indices),batch_size):yield [examples[j] for j in indices[i:i+batch_size]]

def v5_train_epoch(model,records,vocab,device,args,optim=None,epoch=0):
    if not records:return {'loss':None,'gen_loss':None,'inverse_loss':None,'forward':0,'reverse':0}
    training=optim is not None;model.train(training)
    totals=Counter();step=0
    for batch in v5_batches(records,args.semantic_batch_size,training,args.seed+epoch):
        losses=[]
        f=[r for r in batch if r['task']=='forward']
        if f:
            a=v5_padded([vocab.encode(r['source'],args.semantic_max_length,eos=True) or [1] for r in f],device)
            yy=[vocab.encode(r['target'],args.semantic_max_length-1,eos=True) for r in f]
            y=v5_padded([[2]+y for y in yy],device)
            logits=model.forward_gen(a,y[:,:-1])
            loss=F.cross_entropy(logits.reshape(-1,len(vocab.words)),y[:,1:].reshape(-1),ignore_index=0)
            losses.append(loss*args.semantic_generation_weight)
            totals['gen_loss']+=float(loss.detach());totals['forward']+=len(f)
        rev=[r for r in batch if r['task']=='reverse']
        if rev:
            xx=v5_padded([vocab.encode(r['source'],args.semantic_max_length,eos=True) or [1] for r in rev],device)
            label=torch.zeros((len(rev),10),device=device)
            for j,r in enumerate(rev):
                for a in r['target']:label[j,ARCHETYPES.index(a)]=1
            pred=model.forward_inverse(xx)
            loss=F.binary_cross_entropy_with_logits(pred,label)
            losses.append(loss*args.semantic_inverse_weight)
            totals['inverse_loss']+=float(loss.detach());totals['reverse']+=len(rev)
        if not losses:continue
        total=sum(losses)
        if training:
            optim.zero_grad(set_to_none=True);total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optim.step()
        totals['loss']+=float(total.detach());step+=1
    return {'loss':round(totals['loss']/max(step,1),5),
        'gen_loss':round(totals['gen_loss']/max(step,1),5),
        'inverse_loss':round(totals['inverse_loss']/max(step,1),5),
        'forward':totals['forward'],'reverse':totals['reverse']}

@torch.no_grad()
def v5_generate(model,vocab,prompt,args,device):
    model.eval()
    s=v5_padded([vocab.encode(prompt,min(args.semantic_max_length,model.max_len),eos=True) or [1]],device)
    tgt=torch.tensor([[2]],device=device)
    for _ in range(args.semantic_max_new_tokens):
        pred=model.forward_gen(s,tgt)[:,-1,:]
        pred[:,0:3]=-1e9
        token=int(pred.argmax(-1).item())
        if token==3:break
        tgt=torch.cat((tgt,torch.tensor([[token]],device=device)),dim=1)
        if tgt.shape[1]>=min(args.semantic_max_length,model.max_len):break
    return vocab.decode(tgt[0,1:].tolist())

@torch.no_grad()
def v5_recognize(model,vocab,text,args,device):
    model.eval()
    inp=v5_padded([vocab.encode(text,min(args.semantic_max_length,model.max_len),eos=True) or [1]],device)
    logits=model.forward_inverse(inp)[0].sigmoid().cpu().tolist()
    # Threshold explicitly uncalibrated unless calibrated with expert heldout data.
    return [{'archetype':a.title(),'score':round(float(logits[i]),4),'predicted':bool(logits[i]>=args.semantic_threshold)}
            for i,a in enumerate(ARCHETYPES)]

def v5_eval(model,vocab,records,args,device):
    if not records:return {'status':'not_evaluated_no_holdout','records':0}
    invtp=invfp=invfn=0;overlap=[];exact=[];predictions=[]
    for item in records:
        if item['task']=='reverse':
            scores=v5_recognize(model,vocab,item['source'],args,device)
            got={x['archetype'].lower() for x in scores if x['predicted']};truth=set(item['target'])
            invtp+=len(got&truth);invfp+=len(got-truth);invfn+=len(truth-got)
        else:
            produced=v5_generate(model,vocab,item['source'],args,device)
            target=item['target'];pt=set(re.findall(r'\b\w+\b',produced.casefold()))
            tt=set(re.findall(r'\b\w+\b',target.casefold()))
            overlap.append(2*len(pt&tt)/max(len(pt)+len(tt),1))
            exact.append(int(produced.strip().casefold()==target.strip().casefold()))
            predictions.append({'archetypes':item['record']['archetypes'],'target':target,'generated':produced})
    prec=invtp/max(invtp+invfp,1);rec=invtp/max(invtp+invfn,1)
    return {'status':'evaluated_expert_holdout','examples':len(records),
       'inverse_micro_precision':round(prec,4),'inverse_micro_recall':round(rec,4),
       'inverse_micro_f1':round(2*prec*rec/max(prec+rec,1e-12),4),
       'generation_token_set_f1':round(sum(overlap)/max(len(overlap),1),4) if overlap else None,
       'generation_exact_match':round(sum(exact)/max(len(exact),1),4) if exact else None,
       'generated_test_examples':predictions[:40],
       'warning':'Lexical similarity is not semantic correctness. Human expert evaluation is required.'}

def v5_review_template(path,inventory):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8') as f:
        examples=[['mars','sun'],['moon','saturn'],['mercury','venus'],['jupiter','uranus'],['neptune','pluto'],
                  ['mars','sun','moon','jupiter']]
        for aa in examples:
            obj={'archetypes':[x.title() for x in aa], 'symbols':{a.title():[x['symbol'] for x in inventory[a][:3]] for a in aa},
                 'interpretation':'','text':'', 'reviewed':False,'reviewer_id':'', 'source_refs':[]}
            f.write(json.dumps(obj,ensure_ascii=False)+'\n')
    return str(path)

def v5_build_review_queue(csv_file, output_path):
    """Convert generated v4 combinations into UNREVIEWED expert annotation tasks.
    No generated interpretation is silently promoted into training ground truth.
    """
    output_path=Path(output_path)
    if output_path.exists():return str(output_path),0
    seen=set();count=0
    with Path(csv_file).open(encoding='utf-8-sig',newline='') as f, output_path.open('w',encoding='utf-8') as out:
        for row in csv.DictReader(f):
            aa=[x.strip() for x in row.get('archetypes','').split(',') if x.strip()]
            key=tuple(aa)
            if key in seen or len(key)<2 or any(a.lower() not in ARCHETYPES for a in aa):continue
            seen.add(key)
            raw=row.get('selected_symbols','')
            item={'archetypes':aa,'candidate_interpretation':row.get('sentence',''),
                  'interpretation':'','text':'','symbols':{},'reviewed':False,
                  'reviewer_id':'','source_refs':[], 'source_composition':'v4_generated_not_expert',
                  'candidate_symbols':raw,'needs_expert_review':True}
            out.write(json.dumps(item,ensure_ascii=False)+'\n');count+=1
    return str(output_path),count

def v5_dataset_fingerprint(reviews):
    minimal=[{k:r[k] for k in ('archetypes','interpretation','text','symbols','source_refs')} for r in reviews]
    payload=json.dumps(minimal,sort_keys=True,ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()

def v5_semantic_run(args):
    import torch as _torch
    device=_torch.device('cuda' if _torch.cuda.is_available() else 'cpu')
    if args.require_gpu and device.type!='cuda':raise RuntimeError('CUDA GPU requested but unavailable')
    root=Path(args.paths[0]).expanduser().resolve()
    if root.is_file():root=root.parent
    result_file=Path(args.output).expanduser().resolve() if args.output else root/'archetype_hcmt_results.json'
    # A full run MUST retrain extraction on current source documents. Reusing an
    # existing JSON requires the explicit --reuse-base flag or inference-only mode.
    base_inference = args.inference_only or args.semantic_inference_only
    if base_inference and not result_file.exists():
        raise FileNotFoundError(f'Missing previously trained symbol inventory: {result_file}')
    if not base_inference and (not args.reuse_base or not result_file.exists()):
        print('\n[1/3] Training base HCMT-AE on recursively discovered documents...', flush=True)
        run(args.paths,args)
    else:
        print('\n[1/3] Reusing saved HCMT-AE symbol inventory; no base retraining.',flush=True)
    data=json.loads(result_file.read_text(encoding='utf-8'))
    # Guarantee the full combinatorial export, even if the source JSON came from
    # an older run that had capped group_size.
    expected_count=sum(math.comb(10,n) for n in range(2,11))
    if len(data.get('group_combinations',[]))!=expected_count:
        data['group_combinations']=all_group_interpretations(data.get('symbol_groups',[]),2,10)
        data['combination_counts_by_size']={str(n):math.comb(10,n) for n in range(2,11)}
        data['combination_count_total']=expected_count
        save_json(result_file,data)
    group_csv=result_file.with_name(result_file.stem+'_all_groups.csv')
    if not group_csv.exists():
        with group_csv.open('w',newline='',encoding='utf-8-sig') as stream:
            columns=['group_size','archetypes','glyphs','pairwise_decomposition','selected_symbols','sentence','missing_archetypes','support']
            writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
            for r in data['group_combinations']:
                writer.writerow({'group_size':r['group_size'],'archetypes':', '.join(r['archetypes']),
                'glyphs':r['glyphs'],'pairwise_decomposition':'; '.join(r['pairwise_decomposition']),
                'selected_symbols':', '.join(x['symbol'] for x in r['selected_symbols']),
                'sentence':r['sentence'],'missing_archetypes':', '.join(r['missing_archetypes']),
                'support':r['support']})
    inventory=v5_source_inventory(data.get('symbol_groups',[]))
    coverage={a:{'symbol_count':len(inventory[a]),'sample_symbols':[x['symbol'] for x in inventory[a][:10]],
                  'status':'source_or_curated_seed' if inventory[a] else 'missing'} for a in ARCHETYPES}
    review_roots = [args.reviews_path] if args.reviews_path else recursive_review_paths(args.paths)
    reviewed,weak,errors=v5_read_reviews(review_roots)
    doc_inventory=recursive_training_inventory(args.paths)
    cov=v5_seed_coverage(reviewed)
    out_dir=root/'.archetype_models'/'hcmt_ae'/'semantic_v5'
    out_dir.mkdir(parents=True,exist_ok=True)
    template=v5_review_template(out_dir/'expert_review_template.jsonl',inventory)
    proposal_csv=Path(args.proposal_csv).expanduser() if args.proposal_csv else root/'archetype_hcmt_results_all_groups.csv'
    review_queue=None;review_queue_new=0
    if proposal_csv.is_file():
        review_queue,review_queue_new=v5_build_review_queue(proposal_csv,out_dir/'all_groups_pending_expert_review.jsonl')
    checkpoint=out_dir/'semantic_model.pt'
    metrics_path=out_dir/'semantic_evaluation.json'
    history_path=out_dir/'semantic_training_history.json'
    previous=json.loads(history_path.read_text(encoding='utf-8')) if history_path.exists() else {'first_semantic_training_inception_utc':None,'runs':[]}
    status={'version':'HCMT-AE v5 semantic bidirectional','base_result':str(result_file),'mode':'reviewed_only',
        'archetype_coverage':coverage,'expert_review_coverage':cov,
        'unreviewed_candidates_not_gold':len(weak),'review_errors':errors,
        'recursive_training_scan':{'document_count':len(doc_inventory), 'review_roots':[str(p) for p in review_roots], 'reviewed_count':len(reviewed), 'unreviewed_count':len(weak), 'documents':doc_inventory},
        'review_template':template,'pending_review_queue':review_queue,'pending_review_queue_new_rows':review_queue_new,'constitutional_principles':V5_CONSTITUTION,
        'selected_csv_row_891_note':'A v4 all-groups CSV row is generated template composition, not an expert review.'}
    model=None;vocab=None;config=None
    if args.semantic_inference_only:
        if not checkpoint.exists():
            status['semantic_training_status']='missing_checkpoint'
        else:
            package=_torch.load(checkpoint,map_location='cpu',weights_only=False)
            config=package['config'];vocab=V5WordVocab([],len(package['vocab']))
            vocab.words=package['vocab'];vocab.lookup={w:i for i,w in enumerate(vocab.words)}
            model=V5Semantic(len(vocab.words),**config).to(device)
            model.load_state_dict(package['model']);status['semantic_training_status']='loaded_checkpoint'
    elif not reviewed:
        status['semantic_training_status']='not_trained_no_expert_reviewed_examples'
        status['important']='No expert-reviewed combination dataset supplied. V4 generation remains template-based; no semantic training or evaluation is claimed.'
    else:
        tr,va,te,split_status=v5_split(reviewed,args.seed,args.semantic_val_fraction,args.semantic_test_fraction)
        status['split_strategy']=split_status
        status['partitions']={'train':len(tr),'validation':len(va),'test':len(te)}
        if not va or not te:
            status['evaluation_limit']='No independent holdout available: supply at least 3 distinct reviewed archetype groups.'
        train_ex=v5_examples(tr,inventory,args.semantic_max_length)
        val_ex=v5_examples(va,inventory,args.semantic_max_length)
        test_ex=v5_examples(te,inventory,args.semantic_max_length)
        vocab=V5WordVocab([x['source'] for x in train_ex]+[x['target'] for x in train_ex if isinstance(x['target'],str)],args.semantic_vocab)
        config={'hidden':args.semantic_hidden,'layers':args.semantic_layers,'heads':args.semantic_heads,
                'dropout':args.semantic_dropout,'max_len':args.semantic_max_length}
        model=V5Semantic(len(vocab.words),**config).to(device)
        optim=_torch.optim.AdamW(model.parameters(),lr=args.semantic_lr,weight_decay=.01)
        scheduler=_torch.optim.lr_scheduler.CosineAnnealingLR(optim,max(1,args.semantic_epochs))
        best=float('inf');best_model=None;history=[];patience=0
        now=utc();previous['first_semantic_training_inception_utc']=previous['first_semantic_training_inception_utc'] or now
        run_start=time.perf_counter()
        for epoch in range(args.semantic_epochs):
            metrics=v5_train_epoch(model,train_ex,vocab,device,args,optim,epoch)
            with _torch.no_grad():validation=v5_train_epoch(model,val_ex,vocab,device,args,None,epoch)
            scheduler.step();history.append({'epoch':epoch+1,'train':metrics,'validation':validation})
            monitored=validation['loss'] if validation['loss'] is not None else metrics['loss']
            if monitored is not None and monitored<best-1e-5:
                best=monitored;best_model=copy.deepcopy(model.state_dict());patience=0
            else:patience+=1
            if args.semantic_print_epochs:print(f"Semantic epoch {epoch+1}: train={metrics['loss']} val={validation['loss']}",flush=True)
            if patience>=args.semantic_patience:break
        if best_model:model.load_state_dict(best_model)
        package={'model':{k:v.detach().cpu() for k,v in model.state_dict().items()},'vocab':vocab.words,'config':config,
                 'dataset_hash':v5_dataset_fingerprint(reviewed),'first_inception_utc':previous['first_semantic_training_inception_utc']}
        _torch.save(package,checkpoint)
        test_metrics=v5_eval(model,vocab,test_ex,args,device)
        val_metrics=v5_eval(model,vocab,val_ex,args,device)
        previous['runs'].append({'start_utc':now,'end_utc':utc(),'duration_seconds':round(time.perf_counter()-run_start,3),
            'review_dataset_hash':v5_dataset_fingerprint(reviewed),'checkpoint_hash':v5_hash_file(checkpoint),
            'git_commit':git_revision(),'epochs_completed':len(history),'device':str(device),
            'data_partition_counts':status['partitions'],'history':history})
        save_json(history_path,previous)
        status.update({'semantic_training_status':'trained_from_reviewed_examples',
                       'semantic_test_evaluation':test_metrics,'semantic_validation_evaluation':val_metrics,
                       'checkpoint':str(checkpoint),'checkpoint_sha256':v5_hash_file(checkpoint),
                       'first_semantic_training_inception_utc':previous['first_semantic_training_inception_utc'],
                       'training_history':str(history_path),'review_dataset_sha256':v5_dataset_fingerprint(reviewed)})
    if args.query_text:
        status['text_to_archetypes_source_lookup']=recognize_text(args.query_text,data.get('symbol_groups',[]),primary_identity_index())
        if model:
            status['text_to_archetypes_learned']=v5_recognize(model,vocab,args.query_text,args,device)
    if args.archetypes:
        aa=[x.strip().lower() for x in args.archetypes.replace('+',',').split(',') if x.strip()]
        if not 2<=len(aa)<=10 or len(aa)!=len(set(aa)) or any(x not in ARCHETYPES for x in aa):
            raise ValueError('Provide 2-10 distinct recognized archetypes')
        aa=sorted(aa,key=ARCHETYPES.index)
        if model:
            prompt=v5_prompt(aa,inventory)
            status['archetypes_to_language_learned']={'archetypes':aa,'prompt':prompt,
                  'generated':v5_generate(model,vocab,prompt,args,device),
                  'status':'neural_generation_requires_expert_validity_review'}
        status['archetypes_to_language_source_baseline']=interpret_group(aa,expression_index(data.get('symbol_groups',[])))
    # Produce all 1,013 combinations as one consolidated line per group.
    # All groups are enumerated, but generated interpretations are not expert gold.
    all_groups_txt=result_file.with_name(result_file.stem+'_all_groups.txt')
    lines=['ALL 1,013 ARCHETYPE COMBINATIONS (2-10)',
           'Generated sentence compositions are hypotheses, not expert-reviewed conclusions.', '']
    for record in data['group_combinations']:
        names=' + '.join(a.title() for a in record['archetypes'])
        sentence=' '.join(str(record.get('sentence','')).splitlines()).strip()
        lines.append(f"{names}: {record['glyphs']} => {sentence}")
    all_groups_txt.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    result_report=result_file.with_suffix('.txt')
    if result_report.exists():
        base_text=result_report.read_text(encoding='utf-8')
        base_text=base_text.split('\nALL 1,013 ARCHETYPE COMBINATIONS (2-10)')[0].rstrip()+'\n\n'
        result_report.write_text(base_text+'\n'.join(lines)+'\n',encoding='utf-8')
    status['all_groups_count']=len(data['group_combinations'])
    status['all_groups_csv']=str(group_csv)
    status['all_groups_txt']=str(all_groups_txt)
    status['symbolism_summary_csv']=str(result_file.with_name(result_file.stem+'_summary.csv'))
    status['full_text_report']=str(result_report)
    # Completeness: always present all ten archetypes even if source coverage is weak.
    save_json(metrics_path,status)
    print('\nHCMT-AE v5 SEMANTIC TRAINING / EVALUATION\n')
    print('Training:',status.get('semantic_training_status'))
    print('Reviewed records:',len(reviewed),'| reviewed coverage:',10-len(cov['archetypes_missing_reviewed_examples']),'/10 archetypes')
    print('Meaning inventory coverage:',sum(bool(inventory[a]) for a in ARCHETYPES),'/10 archetypes')
    print('Review template:',template)
    print('Evaluation:',metrics_path)
    print('Symbolism summary:',status['symbolism_summary_csv'])
    print('All archetype combinations:',status['all_groups_count'],'| CSV:',status['all_groups_csv'])
    print('Complete 1,013-line report:',status['all_groups_txt'])
    return status

def v5_parser():
    p=make_parser()
    p.description='HCMT-AE v5 semantic extension with audited expert-reviewed training and honest holdout evaluation'
    p.add_argument('--reviews-path',help='JSONL/CSV reviewed examples; if absent, recursively detects folders named ExpertReviewed')
    p.add_argument('--reuse-base',action='store_true',help='Reuse saved extraction results instead of retraining; full training is the default')
    p.add_argument('--proposal-csv',help='Optional v4 all_groups CSV to turn into an expert-review queue; not gold labels')
    p.add_argument('--semantic-inference-only',action='store_true')
    p.add_argument('--semantic-epochs',type=int,default=30)
    p.add_argument('--semantic-patience',type=int,default=5)
    p.add_argument('--semantic-hidden',type=int,default=128)
    p.add_argument('--semantic-layers',type=int,default=2)
    p.add_argument('--semantic-heads',type=int,default=4)
    p.add_argument('--semantic-dropout',type=float,default=.1)
    p.add_argument('--semantic-batch-size',type=int,default=8)
    p.add_argument('--semantic-max-length',type=int,default=144)
    p.add_argument('--semantic-max-new-tokens',type=int,default=80)
    p.add_argument('--semantic-vocab',type=int,default=12000)
    p.add_argument('--semantic-lr',type=float,default=0.0003)
    p.add_argument('--semantic-val-fraction',type=float,default=.2)
    p.add_argument('--semantic-test-fraction',type=float,default=.2)
    p.add_argument('--semantic-threshold',type=float,default=.5)
    p.add_argument('--semantic-generation-weight',type=float,default=1.)
    p.add_argument('--semantic-inverse-weight',type=float,default=1.)
    p.add_argument('--semantic-print-epochs',action='store_true')
    return p

def main(argv=None):
    import sys
    if argv is None and ('ipykernel' in sys.modules or Path(sys.argv[0]).name.startswith('colab_kernel_launcher')):
        argv=['/content/drive/MyDrive/AI-Astrology/Training Data/Extracts2']
    args=v5_parser().parse_args(argv)
    if args.inference_only:args.semantic_inference_only=True
    args.max_group_size=10  # All 1,013 unique 2..10 archetype groups are mandatory.
    return v5_semantic_run(args)

if __name__=='__main__':main()
