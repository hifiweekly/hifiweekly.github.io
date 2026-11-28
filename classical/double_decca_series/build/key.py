import re
def key(c):
    c = re.sub(r'\b289[\s-]', ' ', c)
    m = re.search(r'(?<!\d)(4[3-8]\d)[\s.-]?(\d{3})-\d(?!\d)', c)
    if m: return m.group(1) + m.group(2)
    m = re.search(r'(?<!\d)(47[5-9])\s?(\d{4})(?!\d)', c)
    if m: return m.group(1) + m.group(2)
    m = re.fullmatch(r'\s*(4[3-8]\d{4})2\s*', c)
    if m: return m.group(1)
    return 'X' + re.sub(r'\W', '', c)
def display(k):
    return f'{k[:3]} {k[3:]}-2' if len(k) == 6 else f'{k[:3]} {k[3:]}'
