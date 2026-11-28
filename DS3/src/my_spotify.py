"""Five music recommenders. Run `python src/my_spotify.py --help`."""

import argparse
from array import array
from contextlib import contextmanager
import io
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize


DATA_DIR = Path(__file__).resolve().parents[1] / "datasets"
GENRES = ("Rock", "Rap", "Jazz", "Electronic", "Pop", "Blues", "Country", "Reggae", "New Age")
TOPICS = {"love": "love", "war": "war", "happiness": "happi",
          "loneliness": "loneli", "money": "money"}


@contextmanager
def open_data(directory, filename):
    """Read an original text file or its ZIP without extracting it."""
    path = Path(directory) / filename
    if path.is_file():
        with path.open(encoding="utf-8") as stream:
            yield stream
    elif path.with_suffix(path.suffix + ".zip").is_file():
        with zipfile.ZipFile(path.with_suffix(path.suffix + ".zip")) as archive:
            member = next((n for n in archive.namelist()
                           if Path(n).name in {filename, filename.removeprefix("p02_")}), None)
            if member is None:
                raise ValueError(f"В архиве нет файла {filename}")
            with archive.open(member) as raw, io.TextIOWrapper(raw, encoding="utf-8") as stream:
                yield stream
    else:
        raise FileNotFoundError(f"Нет {path} или {path}.zip; ссылка: datasets/attachments.txt")


def best_indices(scores, k):
    """Descending scores; column index breaks ties deterministically."""
    scores = np.asarray(scores).ravel()
    candidates = np.flatnonzero(np.isfinite(scores))
    if len(candidates) > k:
        cutoff = np.partition(scores[candidates], -k)[-k]
        candidates = candidates[scores[candidates] >= cutoff]
    return candidates[np.lexsort((candidates, -scores[candidates]))[:k]]


class MusicData:
    def __init__(self, directory=DATA_DIR, max_users=None):
        if max_users is not None and max_users < 2:
            raise ValueError("max_users должен быть не меньше 2")
        self.directory = Path(directory)
        with open_data(directory, "p02_unique_tracks.txt") as stream:
            self.tracks = pd.read_csv(stream, sep="<SEP>", engine="python", header=None,
                                      names=["track_id", "song_id", "artist", "title"],
                                      keep_default_na=False)
        self.songs = self.tracks.drop_duplicates("song_id").set_index("song_id")
        self.song_ids = self.songs.index.to_numpy()
        self.song_index = {song: i for i, song in enumerate(self.song_ids)}
        self.user_index = {}
        rows, cols, counts = array("i"), array("i"), array("f")
        popularity = np.zeros(len(self.songs), dtype=np.int64)
        self.total_interactions = 0
        self.unmapped_interactions = 0
        with open_data(directory, "p02_train_triplets.txt") as stream:
            chunks = pd.read_csv(stream, sep="\t", header=None,
                                 names=["user_id", "song_id", "play_count"],
                                 dtype={"play_count": "int32"}, chunksize=500_000)
            for chunk in chunks:
                self.total_interactions += len(chunk)
                mapped = chunk.song_id.map(self.song_index)
                valid = mapped.notna() & (chunk.play_count > 0)
                self.unmapped_interactions += int((~valid).sum())
                chunk = chunk.loc[valid]
                song_codes = mapped.loc[valid].to_numpy(dtype=np.int32)
                plays = chunk.play_count.to_numpy()
                np.add.at(popularity, song_codes, plays)
                new_users = chunk.user_id.unique()
                if max_users is None or len(self.user_index) < max_users:
                    for user in new_users:
                        if user not in self.user_index:
                            self.user_index[user] = len(self.user_index)
                            if max_users is not None and len(self.user_index) >= max_users:
                                break
                user_codes = chunk.user_id.map(self.user_index)
                chosen = user_codes.notna().to_numpy()
                rows.frombytes(user_codes[chosen].to_numpy(dtype=np.int32).tobytes())
                cols.frombytes(song_codes[chosen].tobytes())
                counts.frombytes(plays[chosen].astype(np.float32).tobytes())
        self.user_ids = np.array(list(self.user_index))
        self.matrix = sparse.csr_matrix(
            (np.frombuffer(counts, dtype=np.float32),
             (np.frombuffer(rows, dtype=np.int32), np.frombuffer(cols, dtype=np.int32))),
            shape=(len(self.user_ids), len(self.song_ids)), dtype=np.float32,
        )
        self.songs["play_count"] = popularity
        with open_data(directory, "p02_msd_tagtraum_cd2.cls") as stream:
            self.genres = pd.read_csv(stream, sep="\t", comment="#", header=None,
                                      names=["track_id", "majority_genre", "minority_genre"])

    def table(self, song_ids, with_counts=False):
        columns = ["artist", "title"] + (["play_count"] if with_counts else [])
        result = self.songs.loc[list(song_ids), columns].reset_index(drop=True)
        result.index = pd.RangeIndex(1, len(result) + 1, name="index")
        return result


class PopularRecommender:
    def __init__(self, data):
        self.data = data

    def top_tracks(self, genre=None):
        songs = self.data.songs
        if genre is not None:
            canonical = {g.casefold(): g for g in GENRES}
            if genre.casefold() not in canonical:
                raise ValueError(f"Неизвестный жанр. Доступны: {', '.join(GENRES)}")
            genre = canonical[genre.casefold()]
            tagged = self.data.genres.query("majority_genre == @genre").track_id
            song_ids = self.data.tracks.loc[self.data.tracks.track_id.isin(tagged), "song_id"]
            songs = songs.loc[songs.index.isin(song_ids)]
        songs = songs.loc[songs.play_count > 0].sort_values("play_count", ascending=False,
                                                         kind="stable")
        return self.data.table(songs.index[:100 if genre else 250], with_counts=True)


class LyricsCorpus:
    """musiXmatch is a bag of stems: shuffled pseudo-sentences, not original lyrics."""
    def __init__(self, matrix, vocabulary):
        self.matrix, self.vocabulary = matrix, vocabulary

    def __iter__(self):
        rng = np.random.default_rng(42)
        for i in range(self.matrix.shape[0]):
            start, end = self.matrix.indptr[i:i + 2]
            tokens = np.repeat(self.matrix.indices[start:end],
                               np.minimum(self.matrix.data[start:end], 3))
            rng.shuffle(tokens)
            yield [self.vocabulary[j] for j in tokens]


class CollectionRecommender:
    def __init__(self, data):
        self.data = data
        track_to_song = data.tracks.set_index("track_id").song_id.to_dict()
        rows, cols, counts = array("i"), array("i"), array("i")
        self.song_ids = []
        self.vocabulary = []
        with open_data(data.directory, "p02_mxm_dataset_train.txt") as stream:
            for line in stream:
                if line.startswith("%"):
                    self.vocabulary = line.strip()[1:].split(",")
                elif line.strip() and not line.startswith("#"):
                    fields = line.strip().split(",")
                    if fields[0] not in track_to_song:
                        continue
                    row = len(self.song_ids)
                    self.song_ids.append(track_to_song[fields[0]])
                    for pair in fields[2:]:
                        index, count = map(int, pair.split(":"))
                        rows.append(row)
                        cols.append(index - 1)  # The original indices start at one.
                        counts.append(count)
        if not self.vocabulary or not self.song_ids:
            raise ValueError("Пустой или некорректный musiXmatch")
        self.matrix = sparse.csr_matrix(
            (np.frombuffer(counts, dtype=np.int32),
             (np.frombuffer(rows, dtype=np.int32), np.frombuffer(cols, dtype=np.int32))),
            shape=(len(self.song_ids), len(self.vocabulary)),
        )
        self.word_index = {word: i for i, word in enumerate(self.vocabulary)}
        self.word_vectors = None

    def similar_words(self, keyword):
        if keyword not in TOPICS:
            raise ValueError(f"Неизвестная тема. Доступны: {', '.join(TOPICS)}")
        word = TOPICS[keyword]
        if self.word_vectors is None:
            from gensim.models import Word2Vec
            model = Word2Vec(LyricsCorpus(self.matrix, self.vocabulary), vector_size=50,
                             window=10, min_count=5, workers=1, seed=42, epochs=5)
            self.word_vectors = model.wv
        return self.word_vectors.most_similar(word, topn=5)

    def recommend(self, keyword, method="baseline", threshold=2):
        if keyword not in TOPICS:
            raise ValueError(f"Неизвестная тема. Доступны: {', '.join(TOPICS)}")
        if method not in {"baseline", "word2vec"}:
            raise ValueError("method: baseline или word2vec")
        if threshold < 1:
            raise ValueError("threshold должен быть положительным")
        words = [TOPICS[keyword]]
        if method == "word2vec":
            words.extend(word for word, _ in self.similar_words(keyword))
        indices = [self.word_index[word] for word in words if word in self.word_index]
        if not indices:
            raise ValueError("Ключевое слово отсутствует в словаре")
        occurrences = np.asarray(self.matrix[:, indices].sum(axis=1)).ravel()
        selected = np.asarray(self.song_ids)[occurrences >= threshold]
        songs = self.data.songs.loc[self.data.songs.index.isin(selected)]
        songs = songs.loc[songs.play_count > 0].sort_values("play_count", ascending=False,
                                                         kind="stable").head(50)
        return self.data.table(songs.index, with_counts=True)


class CollaborativeRecommender:
    def __init__(self, data, matrix=None, neighbors=100):
        if neighbors < 1:
            raise ValueError("neighbors должен быть положительным")
        self.data, self.neighbors = data, neighbors
        self.matrix = (data.matrix if matrix is None else matrix).copy().tocsr()
        self.matrix.eliminate_zeros()
        self.matrix.data[:] = 1  # Implicit feedback: listened / did not listen.
        self.popularity = np.asarray(self.matrix.sum(axis=0)).ravel()
        self.user_vectors = normalize(self.matrix, axis=1)
        self.item_vectors = normalize(self.matrix, axis=0).tocsc()

    def user_scores(self, user, method="user"):
        history = self.matrix.getrow(user)
        if method == "user":
            similarity = (self.user_vectors @ self.user_vectors.getrow(user).T).toarray().ravel()
            similarity[user] = -np.inf
            nearest = best_indices(similarity, self.neighbors)
            nearest = nearest[similarity[nearest] > 0]
            scores = np.asarray(self.matrix[nearest].T @ similarity[nearest]).ravel()
        elif method == "item":
            # Sum cosine similarities to tracks in this user's training history.
            audience = self.item_vectors @ history.T
            scores = (self.item_vectors.T @ audience).toarray().ravel()
        else:
            raise ValueError("method: user или item")
        if not np.any(scores > 0):
            scores = self.popularity.copy()
        scores[history.indices] = -np.inf
        return scores

    def recommend_user(self, user_id, method="user"):
        user = self.data.user_index.get(user_id)
        if user is None:
            scores = self.popularity.copy()  # Cold start: training popularity.
        else:
            scores = self.user_scores(user, method)
        return self.data.table(self.data.song_ids[best_indices(scores, 10)])

    def recommend_track(self, track_id):
        if track_id in self.data.song_index:
            song_id = track_id
        else:
            match = self.data.tracks.loc[self.data.tracks.track_id == track_id, "song_id"]
            if match.empty:
                raise ValueError(f"Неизвестный track_id / song_id: {track_id}")
            song_id = match.iloc[0]
        item = self.data.song_index[song_id]
        scores = (self.item_vectors.T @ self.item_vectors[:, item]).toarray().ravel()
        if not np.any(scores > 0):
            scores = self.popularity.copy()
        scores[item] = -np.inf
        return self.data.table(self.data.song_ids[best_indices(scores, 10)])


def evaluate(data, n_users=500, item_fraction=0.5, seed=42):
    """Hold out a rectangular users x items block; rank against the full catalog."""
    if n_users < 1 or not 0 < item_fraction < 1:
        raise ValueError("Нужны n_users > 0 и 0 < item_fraction < 1")
    rng = np.random.default_rng(seed)
    matrix = data.matrix
    eligible = np.flatnonzero(np.diff(matrix.indptr) >= 20)
    if not len(eligible):
        raise ValueError("Нет пользователей хотя бы с 20 треками для оценки")
    users = rng.choice(eligible, min(n_users, len(eligible)), replace=False)
    active_items = np.flatnonzero(np.asarray(matrix.getnnz(axis=0)).ravel())
    held_items = rng.choice(active_items, max(1, int(len(active_items) * item_fraction)),
                            replace=False)
    is_held_item = np.zeros(matrix.shape[1], dtype=bool)
    is_held_item[held_items] = True
    train = matrix.copy()
    truth = {}
    for user in users:
        start, end = train.indptr[user:user + 2]
        mask = is_held_item[train.indices[start:end]]
        truth[user] = train.indices[start:end][mask].copy()
        train.data[start:end][mask] = 0
    train.eliminate_zeros()
    model = CollaborativeRecommender(data, train)
    values = {"popularity": [], "user-user": [], "item-item": []}
    for user in users:
        known = train.getrow(user).indices
        scores = model.popularity.copy()
        scores[known] = -np.inf
        predictions = {"popularity": best_indices(scores, 10),
                       "user-user": best_indices(model.user_scores(user, "user"), 10),
                       "item-item": best_indices(model.user_scores(user, "item"), 10)}
        for name, predicted in predictions.items():
            assert not np.intersect1d(predicted, known).size
            values[name].append(np.isin(predicted, truth[user]).sum() / 10)
    result = pd.DataFrame({"precision@10": {name: np.mean(value)
                                           for name, value in values.items()}})
    result["users"] = len(users)
    result["test_interactions"] = sum(map(len, truth.values()))
    return result


def main():
    parser = argparse.ArgumentParser(description="MySpotify: обязательные рекомендации")
    parser.add_argument("command", choices=["top", "genre", "collection", "user", "track", "evaluate"])
    parser.add_argument("value", nargs="?", help="Жанр, тема, user_id или track_id / song_id")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--max-users", type=int, default=None,
                        help="Ограничение пользователей для учебного эксперимента (по умолчанию все)")
    parser.add_argument("--method", choices=["baseline", "word2vec"], default="baseline")
    args = parser.parse_args()
    if args.command in {"genre", "collection", "user", "track"} and args.value is None:
        parser.error("Для этой команды нужен аргумент value")
    try:
        data = MusicData(args.data_dir, args.max_users)
        if args.command == "top":
            result = PopularRecommender(data).top_tracks()
        elif args.command == "genre":
            result = PopularRecommender(data).top_tracks(args.value)
        elif args.command == "collection":
            result = CollectionRecommender(data).recommend(args.value, args.method)
        elif args.command == "user":
            result = CollaborativeRecommender(data).recommend_user(args.value)
        elif args.command == "track":
            result = CollaborativeRecommender(data).recommend_track(args.value)
        else:
            result = evaluate(data)
        print(result.to_string())
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
