# -*- coding: utf-8 -*-
"""
DGH extractor for patent technical functions — v2.

Изменения относительно v1:
  1. G теперь включает прилагательные/причастия, стоящие перед головным
     существительным (например «аэродинамической эффективности» → G целиком).
  2. Если какой-либо компонент D, G или H отсутствует (= «-»), такой DGH
     НЕ выводится (строка остаётся пустой / этот фрагмент пропускается).

D = действие (verbal noun, 1 word)
G = объект (прилагательные-модификаторы + головное существительное)
H = условие/контекст (всё после G, а также начальные прил. если D не было)

Usage:
  python DGH_extractor_v2.py input.csv output.csv --col 1
  python DGH_extractor_v2.py input.csv output.csv --col "Функция"
  python DGH_extractor_v2.py input.csv output.csv
"""

import csv
import re
import sys
import argparse

# ────────────────────────────────────────────────────────────
# Окончания прилагательных/причастий
# ────────────────────────────────────────────────────────────
ADJ_GEN_ENDINGS = [
    # Единственное число мужской/средний род — родительный падеж прил.
    'ого', 'его',
    # Множественное число — родительный падеж прил./прич.
    'ых', 'их',
    # Единственное число женский род (прил./прич. в р.п.)
    'ой',
    # Причастия женского рода в -ей
    'ющей', 'ающей', 'ившей', 'вшей', 'шей', 'щей',
    # Причастные окончания мн.ч.
    'ших', 'щих', 'вших', 'ющих', 'ающих', 'яющих',
    'емых', 'имых', 'омых',
    'нных', 'тых',
    # Прилагательные в именительном/винительном падеже среднего рода
    'ное', 'зное', 'дное', 'тное', 'вное', 'рное', 'пное', 'мное', 'жное', 'чное',
    'льное', 'ельное', 'альное', 'уальное',
    # Наречия на -ски, -цки, -чески
    'ски', 'цки', 'чески',
    # Прилагательные в именительном/винительном падеже
    'ая', 'яя',
    'ый',
    'ые',
    'ее',
]

# Союзы — пропускаем при поиске G
CONJUNCTIONS = {'и', 'или', 'либо', 'а', 'но', 'также', 'ни', 'да', 'притом', 'причём'}

# Координирующие союзы (могут соединять два G)
COORD_CONJUNCTIONS = {'и', 'или', 'либо'}

# Предлоги, которые начинают H
H_PREPOSITIONS = {
    'от', 'для', 'при', 'в', 'с', 'на', 'из', 'по', 'к', 'до',
    'об', 'о', 'про', 'через', 'под', 'над', 'за', 'перед',
    'между', 'без', 'после', 'во', 'вне', 'благодаря', 'путём',
    'путем', 'вследствие', 'посредством', 'относительно', 'согласно',
    'ввиду', 'вместо', 'наряду', 'помимо', 'около', 'среди', 'ради',
}

# Многословные предлоги
H_MULTI_PREPOSITIONS = [
    'с помощью', 'во время', 'на основе', 'на основании',
    'в ходе', 'в процессе', 'в условиях', 'в области',
    'в виде', 'в случае', 'в зависимости', 'за счёт', 'за счет',
    'по отношению', 'по сравнению', 'в отличие', 'в целях',
    'с целью', 'с использованием', 'с применением',
    'путём использования', 'путем использования',
]


# ────────────────────────────────────────────────────────────
# Утилиты
# ────────────────────────────────────────────────────────────

def clean_word(word):
    """Убрать знаки препинания с краёв слова."""
    return word.strip('.,;:()[]"\'\u2013\u2014-').lower()


def is_adj_genitive(word):
    """
    Проверить, является ли слово прилагательным/причастием в родительном падеже.
    """
    w = clean_word(word)
    if len(w) < 4:
        return False
    for ending in sorted(ADJ_GEN_ENDINGS, key=len, reverse=True):
        if w.endswith(ending) and len(w) > len(ending) + 1:
            return True
    return False


def is_preposition(word):
    return clean_word(word) in H_PREPOSITIONS


def is_noun_candidate(word):
    """
    Проверить, является ли слово кандидатом на головное существительное G.
    НЕ прилагательное/причастие, НЕ предлог, НЕ союз, длина >= 2.
    """
    w = clean_word(word)
    if len(w) < 2:
        return False
    if w in CONJUNCTIONS:
        return False
    if w in H_PREPOSITIONS:
        return False
    if is_adj_genitive(word):
        return False
    return True


# ────────────────────────────────────────────────────────────
# Поиск G (с прилагательными-модификаторами)
# ────────────────────────────────────────────────────────────

def find_g_with_adjs(remaining):
    """
    Найти G в списке remaining (слова после D).
    Обрабатывает три паттерна:
      1) adj1 adj2 ... noun           → один G = «adj1 adj2 ... noun»
      2) adj1 и adj2 noun             → координированные прилагательные:
                                         два G с общим noun
      3) noun (без прилагательных)    → один G = «noun»

    Возвращает кортеж:
      (adj_groups, noun_index, conj_indices)
    где:
      adj_groups — список списков индексов прилагательных:
          [[0,1], [3]]  означает две группы: (adj@0,adj@1) и (adj@3)
          каждая группа + noun = один G
      noun_index — индекс головного существительного (-1 если не найден)
      conj_indices — индексы союзов между координированными прилагательными
                     (чтобы не попали в H)
    """
    # Собираем все прилагательные и союзы перед первым существительным/предлогом
    tokens = []  # (index, type) where type = 'adj', 'conj', 'noun', 'prep'
    for i, word in enumerate(remaining):
        w = clean_word(word)
        if w in H_PREPOSITIONS:
            tokens.append((i, 'prep'))
            break
        if w in COORD_CONJUNCTIONS:
            tokens.append((i, 'conj'))
            continue
        if w in CONJUNCTIONS:
            tokens.append((i, 'conj'))
            continue
        if is_adj_genitive(word):
            tokens.append((i, 'adj'))
            continue
        # Существительное-кандидат
        tokens.append((i, 'noun'))
        break

    # Найти noun
    noun_idx = -1
    for idx, typ in tokens:
        if typ == 'noun':
            noun_idx = idx
            break

    if noun_idx == -1:
        return [[]], -1, []

    # Собираем прилагательные перед noun, разбивая по союзам
    # Пример: простой(adj) и(conj) надежной(adj) конструкции(noun)
    #   → группы: [[простой_idx], [надежной_idx]]
    adj_groups = []
    current_group = []
    conj_indices = []

    for idx, typ in tokens:
        if idx == noun_idx:
            break
        if typ == 'adj':
            current_group.append(idx)
        elif typ == 'conj':
            conj_indices.append(idx)
            if current_group:
                adj_groups.append(current_group)
                current_group = []
            # Если нет текущей группы — союз просто разделяет

    # Последняя группа
    if current_group:
        adj_groups.append(current_group)

    # Если нет координации (0 или 1 группа), возвращаем как одну группу
    if len(adj_groups) <= 1:
        all_adjs = []
        for idx, typ in tokens:
            if idx == noun_idx:
                break
            if typ == 'adj':
                all_adjs.append(idx)
        return [all_adjs], noun_idx, []

    # Есть координация прилагательных → несколько групп, общий noun
    return adj_groups, noun_idx, conj_indices


def find_coordinated_gs(remaining, g1_adj_groups, g1_noun_idx, g1_conj_indices):
    """
    После нахождения G1 (с adj_groups, noun_idx, conj_indices), проверяем:
    есть ли за ним координирующий союз и далее ещё одно G2 (noun-level).

    Возвращает список кортежей [(adj_groups, noun_index, conj_indices), ...].
    Первый элемент — сам G1.
    """
    gs = [(g1_adj_groups, g1_noun_idx, g1_conj_indices)]

    pos = g1_noun_idx + 1
    while pos < len(remaining):
        w = clean_word(remaining[pos])

        # Ожидаем координирующий союз
        if w not in COORD_CONJUNCTIONS:
            break

        pos += 1  # пропускаем союз

        # Собираем прилагательные перед возможным G2
        adj_before = []
        while pos < len(remaining) and is_adj_genitive(remaining[pos]):
            adj_before.append(pos)
            pos += 1

        # Проверяем, есть ли существительное-кандидат
        if pos < len(remaining) and is_noun_candidate(remaining[pos]):
            gs.append(([adj_before], pos, []))
            pos += 1
        else:
            # Нет G2 — откатываемся, союз и далее остаются в H
            break

    return gs


# ────────────────────────────────────────────────────────────
# Основная функция извлечения DGH из одной фразы
# ────────────────────────────────────────────────────────────

def extract_dgh_from_phrase(phrase):
    """
    Извлечь D, G, H из одной технической функции.
    Возвращает СПИСОК строк «D: ... | G: ... | H: ...»
    (может быть >1 при координированных G).

    Если D или G отсутствуют, возвращает пустой список.
    """
    phrase = phrase.strip().rstrip('.;').strip()
    if not phrase:
        return []

    words = phrase.split()
    if not words:
        return []

    # ── Определяем D ──
    # Пропускаем начальный предлог (например «при измерении...» → D = измерении)
    skip_prefix = 0
    if clean_word(words[0]) in H_PREPOSITIONS and len(words) >= 2:
        skip_prefix = 1
    # Пропускаем многословные предлоги
    lower_phrase = phrase.lower()
    for mp in sorted(H_MULTI_PREPOSITIONS, key=len, reverse=True):
        if lower_phrase.startswith(mp):
            skip_prefix = len(mp.split())
            break

    NOM_ADJ_ENDINGS = ('ая', 'яя', 'ый', 'ое', 'ее', 'ые')
    start = skip_prefix
    if start < len(words) - 1:
        w0 = clean_word(words[start])
        w1 = clean_word(words[start + 1]) if start + 1 < len(words) else ''
        if (any(w0.endswith(e) for e in NOM_ADJ_ENDINGS) and
                w1 and
                w1 not in H_PREPOSITIONS and
                w1 not in CONJUNCTIONS and
                not is_adj_genitive(words[start + 1])):
            start += 1

    D = words[start].rstrip(',;.')
    # d_adj = прилагательные перед D (если start сдвинулся из-за прил. в им.п.)
    # Не включаем пропущенные предлоги (skip_prefix)
    d_adj = ' '.join(words[skip_prefix:start]) if start > skip_prefix else ''

    if len(words) <= start + 1:
        # Только D, нет ни G ни H → пропускаем (нет полного DGH)
        return []

    remaining = words[start + 1:]

    # ── Ищем G (с прилагательными-модификаторами) ──
    g_adj_groups, g_noun_idx, g_conj_indices = find_g_with_adjs(remaining)

    if g_noun_idx == -1:
        # G не найден → пропускаем
        return []

    # ── Проверяем координированные G на уровне существительных (noun1 и noun2) ──
    gs = find_coordinated_gs(remaining, g_adj_groups, g_noun_idx, g_conj_indices)

    # ── Разворачиваем каждый G-элемент ──
    # Каждый элемент gs = (adj_groups, noun_idx, conj_indices)
    # Если adj_groups содержит >1 группу → координированные прилагательные,
    # раскладываем в несколько DGH с общим noun.
    # Итого: список (adj_list_for_this_G, noun_idx)
    expanded_gs = []
    # Индексы, занятые всеми G и их внутренними союзами (не должны попасть в H)
    all_occupied = set()

    for adj_groups, noun_idx, conj_idxs in gs:
        all_occupied.add(noun_idx)
        all_occupied.update(conj_idxs)
        for grp in adj_groups:
            all_occupied.update(grp)

        if len(adj_groups) <= 1:
            # Один G (возможно с прилагательными, возможно без)
            adjs = adj_groups[0] if adj_groups else []
            expanded_gs.append((adjs, noun_idx))
        else:
            # Координированные прилагательные → несколько G с общим noun
            for grp in adj_groups:
                expanded_gs.append((grp, noun_idx))

    # Межнодовые союзы (между разными noun-level G) тоже в occupied
    if len(gs) > 1:
        first_noun = gs[0][1]
        last_noun = gs[-1][1]
        for i in range(first_noun + 1, last_noun):
            if i not in all_occupied:
                w = clean_word(remaining[i])
                if w in COORD_CONJUNCTIONS:
                    all_occupied.add(i)

    if len(expanded_gs) == 1:
        # ── Обычный случай — один G ──
        adj_idxs, noun_idx = expanded_gs[0]
        g_words = [remaining[a].rstrip(',;.') for a in adj_idxs] + [remaining[noun_idx].rstrip(',;.')]
        G = ' '.join(g_words)

        # H = всё что не вошло в D и G
        h_words = []
        if d_adj:
            h_words.append(d_adj)
        for i, w in enumerate(remaining):
            if i not in all_occupied:
                h_words.append(w.rstrip(','))
        H = ' '.join(h_words).strip()
        if not H:
            H = '-'

        return [f"D: {D} | G: {G} | H: {H}"]

    # ── Несколько G (из координации прилагательных и/или существительных) ──
    # Общий хвост H = всё после последнего noun
    last_noun_idx = max(noun_idx for _, noun_idx in expanded_gs)
    post_all_g = remaining[last_noun_idx + 1:]

    results = []
    for adj_idxs, noun_idx in expanded_gs:
        g_words = [remaining[a].rstrip(',;.') for a in adj_idxs] + [remaining[noun_idx].rstrip(',;.')]
        G = ' '.join(g_words)

        h_words = []
        if d_adj:
            h_words.append(d_adj)
        # Общий хвост
        h_words.extend(post_all_g)
        H = ' '.join(h_words).strip()
        if not H:
            H = '-'

        results.append(f"D: {D} | G: {G} | H: {H}")

    return results


# ────────────────────────────────────────────────────────────
# Разбиение на фразы и сборка результата
# ────────────────────────────────────────────────────────────

def extract_dgh(y_value):
    """
    Извлечь DGH из колонки.
    Значение может содержать несколько функций, разделённых:
      - точкой с запятой ;
      - запятой с предлогом «при» (", при")
    """
    if not y_value or not y_value.strip():
        return ''

    # Разделяем по «;» и по «, при» (два действия в одном предложении)
    phrases = [p.strip() for p in re.split(r';|,\s*(?=при\s)', y_value) if p.strip()]
    if not phrases:
        return ''

    results = []
    for phrase in phrases:
        dghs = extract_dgh_from_phrase(phrase)
        results.extend(dghs)

    return ' ; '.join(results)


# ────────────────────────────────────────────────────────────
# CLI
# ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='DGH extractor v2 for patent technical functions.'
    )
    parser.add_argument('input_file', help='Путь к входному CSV файлу')
    parser.add_argument('output_file', help='Путь к выходному CSV файлу')
    parser.add_argument(
        '--col', default='1',
        help='Индекс колонки (с 0) или её название (по умолчанию: 1)'
    )
    args = parser.parse_args()

    csv.field_size_limit(10 * 1024 * 1024)

    with open(args.input_file, encoding='utf-8-sig', newline='') as f:
        reader = csv.reader(f)
        rows = list(reader)

    header = rows[0]
    data_rows = rows[1:]

    try:
        col_idx = int(args.col)
    except ValueError:
        if args.col in header:
            col_idx = header.index(args.col)
        else:
            print(f'Ошибка: колонка "{args.col}" не найдена.')
            print(f'Доступные колонки: {header}')
            return

    if col_idx < 0 or col_idx >= len(header):
        print(f'Ошибка: индекс колонки {col_idx} вне диапазона (0–{len(header) - 1}).')
        print(f'Доступные колонки: {header}')
        return

    print(f'Входной файл:  {args.input_file}')
    print(f'Выходной файл: {args.output_file}')
    print(f'Колонка:        [{col_idx}] "{header[col_idx]}"')
    print(f'Строк данных:   {len(data_rows)}')
    print()

    output_rows = [header + ['DGH']]

    for i, row in enumerate(data_rows):
        y_value = row[col_idx] if len(row) > col_idx else ''
        dgh = extract_dgh(y_value)
        output_rows.append(row + [dgh])

        if (i + 1) % 500 == 0:
            print(f'  Обработано {i + 1}/{len(data_rows)} строк...')

    with open(args.output_file, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerows(output_rows)

    print(f'\nГотово! Обработано {len(data_rows)} строк.')
    print(f'Сохранено: {args.output_file}')

    print('\n--- Образец (первые 30 строк) ---')
    for row in output_rows[1:31]:
        val = row[col_idx][:70] + '...' if len(row[col_idx]) > 70 else row[col_idx]
        dgh = row[-1][:100] + '...' if len(row[-1]) > 100 else row[-1]
        print(f'Вход: {val}')
        print(f'DGH:  {dgh}')
        print()


if __name__ == '__main__':
    main()
