# english_words.txt.gz

Source: `/usr/share/dict/web2` (Webster's Second International, 1934), as linked from `/usr/share/dict/words` on macOS (FreeBSD word list, `/usr/share/dict/README`).

Licence: public domain. `/usr/share/dict/README` states that the 1934 copyright "has lapsed, according to the supplier".

Format: gzip-compressed, UTF-8, lower-cased, alphabetic words only (`str.isalpha()`), de-duplicated and sorted, one word per line. This is the same set the former runtime loader built from `/usr/share/dict/words`, so behaviour is unchanged on macOS and identical in Docker (234,454 words).

Used by: `app/medswin/topical.py` (`_english_words`). A missing file raises `FileNotFoundError`.
