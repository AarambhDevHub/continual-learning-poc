//! `src/dataset/names_facts.rs` — Stage 1 synthetic corpus generator.
//!
//! Generates a deterministic, probe-based dataset of names-facts sentences:
//!
//! ```text
//! "Alice's favorite color is blue."
//! "Raj's hobby is painting."
//! "Maria works as a teacher."
//! "Kenji's pet is a cat."
//! ```
//!
//! Produces three `.jsonl` files:
//!
//! | File | Contents |
//! |------|----------|
//! | `data/stage1_names_facts.jsonl`       | Training corpus (`Vec<Example>`) |
//! | `data/stage1_probes.jsonl`            | Held-out generalization probes (`Vec<Example>`) |
//! | `data/stage1_forgetting_probes.jsonl` | Cloze probes from a fixed train subset (`Vec<ClozeProbe>`) |
//!
//! The forgetting probes are the measurement instrument: re-evaluated after Stage 2,
//! the accuracy delta is the forgetting number.

// Public API will be consumed by Phase 4 (training) and Phase 5/7 (eval/forgetting).
// Suppress dead_code until those phases wire in.
#![allow(dead_code)]

use std::collections::HashSet;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::error::{PocError, Result};

// ---------------------------------------------------------------------------
// Core types
// ---------------------------------------------------------------------------

/// One training sentence: a `(name, attribute, value, text)` tuple.
///
/// Serialized to JSON as:
/// ```json
/// {"name":"Alice","attribute":"favorite_color","value":"blue","text":"Alice's favorite color is blue."}
/// ```
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Example {
    /// Fictional first name, e.g. `"Alice"`
    pub name: String,
    /// Attribute key, e.g. `"favorite_color"`
    pub attribute: String,
    /// Attribute value, e.g. `"blue"`
    pub value: String,
    /// Rendered natural-language sentence, e.g. `"Alice's favorite color is blue."`
    pub text: String,
}

/// One cloze-style evaluation probe.
///
/// `prompt + expected` reconstructs the original sentence (minus trailing `.`).
///
/// ```json
/// {"name":"Alice","attribute":"favorite_color","prompt":"Alice's favorite color is","expected":" blue"}
/// ```
///
/// Note: `expected` has a **leading space** (` blue`, not `blue`). This matches the
/// ByteLevel tokenizer's encoding of word-initial tokens so token-level accuracy
/// comparisons in Phase 7 require no post-processing.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ClozeProbe {
    /// Fictional first name
    pub name: String,
    /// Attribute key
    pub attribute: String,
    /// Sentence stem up to (but not including) the expected value.
    /// e.g. `"Alice's favorite color is"`
    pub prompt: String,
    /// The expected completion. Leading space preserved; no trailing period.
    /// e.g. `" blue"`
    pub expected: String,
}

// ---------------------------------------------------------------------------
// Static data tables
// ---------------------------------------------------------------------------

/// 200 fictional first names, culturally diverse.
/// `#[rustfmt::skip]` keeps this data table in its hand-formatted tabular layout.
#[rustfmt::skip]
static NAMES: &[&str] = &[
    // A
    "Aiko",    "Akira",   "Alba",    "Alec",    "Alexei",  "Alice",   "Alinta",  "Amara",
    "Amira",   "Anaya",   "Anika",   "Aoife",   "Arjun",   "Aryan",   "Asher",   "Astrid",
    "Aya",     "Ayasha",
    // B
    "Bashir",  "Beatrix", "Bela",    "Bianca",  "Binti",   "Blair",   "Bo",      "Bryn",
    // C
    "Caden",   "Callum",  "Camille", "Cass",    "Cedar",   "Chiara",  "Ciara",   "Clio",
    // D
    "Dani",    "Daria",   "Darko",   "Deja",    "Demi",    "Dev",     "Dhruv",   "Diya",
    // E
    "Elan",    "Elio",    "Elora",   "Emil",    "Emre",    "Enzo",    "Eshe",    "Esme",
    // F
    "Fabian",  "Farai",   "Faris",   "Fatou",   "Felix",   "Femi",    "Fern",    "Finn",
    // G
    "Gaia",    "Gali",    "Gemma",   "Gio",     "Glen",    "Grey",    "Gus",
    // H
    "Hana",    "Haruki",  "Haya",    "Hemi",    "Hina",    "Hiro",    "Hollis",
    // I
    "Idris",   "Ilaria",  "Imani",   "Ines",    "Ira",     "Isla",    "Iva",     "Ivy",
    // J
    "Jada",    "Jai",     "Jaya",    "Jian",    "Jiro",    "Jonas",   "Joon",    "Josie",
    // K
    "Kaia",    "Kai",     "Kenji",   "Kira",    "Klara",   "Kofi",    "Kojo",    "Komi",
    // L
    "Laia",    "Lara",    "Lars",    "Layla",   "Lena",    "Leo",     "Lexi",    "Liang",
    // M
    "Maia",    "Malak",   "Malia",   "Mara",    "Maria",   "Maris",   "Mats",    "Maya",
    "Mele",    "Mia",     "Mika",    "Milan",   "Mina",    "Mira",    "Miso",    "Moa",
    // N
    "Nadia",   "Nao",     "Nara",    "Naya",    "Neil",    "Nia",     "Niamh",   "Niko",
    "Nila",    "Nina",    "Noa",     "Noel",
    // O
    "Obi",     "Ode",     "Ola",     "Omar",    "Ona",     "Ora",     "Oren",    "Orla",
    // P
    "Pari",    "Parker",  "Pax",     "Paz",     "Pia",     "Pina",
    // Q-R
    "Quin",    "Radhika", "Rai",     "Raj",     "Rania",   "Ravi",    "Ren",     "Reva",
    "Rico",    "Riel",    "Rika",    "Riku",    "Rima",    "Rio",     "Risa",    "Roan",
    // S
    "Sable",   "Sachi",   "Sade",    "Sae",     "Sage",    "Sahar",   "Sai",     "Saima",
    "Sam",     "Sana",    "Sasha",   "Sati",    "Selma",   "Sena",    "Shirin",  "Sho",
    "Sia",     "Sid",     "Sigrid",  "Sila",    "Sione",   "Skye",    "Sloan",   "Sol",
    // T
    "Tai",     "Tala",    "Tali",    "Tao",     "Tara",    "Tavi",    "Teo",     "Thea",
    "Tia",     "Tilo",    "Timo",    "Tiva",    "Toma",    "Tora",    "Tuli",
    // U-V
    "Uma",     "Uri",     "Vada",    "Vale",    "Vana",    "Vera",    "Vik",     "Vika",
    // W-X
    "Wade",    "Wren",    "Xena",    "Xia",     "Xio",
    // Y-Z
    "Yael",    "Yara",    "Yori",    "Yuki",    "Yuna",    "Zaid",    "Zara",    "Zeke",
    "Zena",    "Zero",    "Zeta",    "Zia",     "Zion",    "Zoe",     "Zora",
];

/// Attribute categories: (key, template_fn, values).
///
/// `template_fn` takes `(name, value)` and returns the full sentence.
/// Using a slice of `(&str, fn(&str, &str) -> String, &[&str])` would require
/// `fn` pointers, which don't play well with `const`. Instead we use an index-
/// dispatched render below via `render_sentence`.
static ATTRIBUTE_KEYS: &[&str] = &["favorite_color", "hobby", "occupation", "pet"];

static ATTRIBUTE_VALUES: &[&[&str]] = &[
    // favorite_color (index 0)
    &[
        "red", "blue", "green", "purple", "orange", "yellow", "pink", "teal", "silver", "gold",
    ],
    // hobby (index 1)
    &[
        "painting",
        "cooking",
        "running",
        "reading",
        "cycling",
        "singing",
        "hiking",
        "coding",
        "gardening",
        "sculpting",
    ],
    // occupation (index 2)
    &[
        "teacher",
        "doctor",
        "engineer",
        "chef",
        "architect",
        "musician",
        "pilot",
        "librarian",
        "botanist",
        "sculptor",
    ],
    // pet (index 3)
    &[
        "cat", "dog", "rabbit", "parrot", "turtle", "hamster", "fish", "lizard", "snake", "ferret",
    ],
];

/// Render a full sentence for a given attribute index.
fn render_sentence(attr_idx: usize, name: &str, value: &str) -> String {
    match attr_idx {
        0 => format!("{}'s favorite color is {}.", name, value),
        1 => format!("{}'s hobby is {}.", name, value),
        2 => format!("{} works as a {}.", name, value),
        3 => format!("{}'s pet is a {}.", name, value),
        _ => unreachable!("attr_idx out of range"),
    }
}

/// Build the cloze prompt stem (everything before the value, no trailing space).
fn render_prompt(attr_idx: usize, name: &str) -> String {
    match attr_idx {
        0 => format!("{}'s favorite color is", name),
        1 => format!("{}'s hobby is", name),
        2 => format!("{} works as a", name),
        3 => format!("{}'s pet is a", name),
        _ => unreachable!("attr_idx out of range"),
    }
}

// ---------------------------------------------------------------------------
// Public functions
// ---------------------------------------------------------------------------

/// Generate a deterministic shuffled list of `(name, attribute, value)` examples.
///
/// Uses [`rand::rngs::StdRng`] seeded with `seed` — calling this function twice
/// with the same arguments always returns an identical `Vec<Example>`.
///
/// Each `(name, attribute)` pair appears **at most once** (no two entries share
/// the same name + attribute category). If `n_examples` exceeds the total possible
/// unique pairs (≈200 names × 4 attrs = 800), it is clamped.
pub fn generate_corpus(n_examples: usize, seed: u64) -> Vec<Example> {
    let mut rng = StdRng::seed_from_u64(seed);

    // Build every possible (name_idx, attr_idx, value_idx) triple.
    let mut all_triples: Vec<(usize, usize, usize)> = Vec::new();
    for name_idx in 0..NAMES.len() {
        for (attr_idx, values) in ATTRIBUTE_VALUES.iter().enumerate() {
            for value_idx in 0..values.len() {
                all_triples.push((name_idx, attr_idx, value_idx));
            }
        }
    }

    // Shuffle for randomness, then take up to n_examples.
    all_triples.shuffle(&mut rng);
    let take = n_examples.min(all_triples.len());

    // For each (name, attr) we only want one entry — keep a seen set.
    let mut seen_pairs: HashSet<(usize, usize)> = HashSet::new();
    let mut examples = Vec::with_capacity(take);

    for (name_idx, attr_idx, value_idx) in all_triples {
        if seen_pairs.contains(&(name_idx, attr_idx)) {
            continue;
        }
        seen_pairs.insert((name_idx, attr_idx));

        let name = NAMES[name_idx].to_string();
        let attribute = ATTRIBUTE_KEYS[attr_idx].to_string();
        let value = ATTRIBUTE_VALUES[attr_idx][value_idx].to_string();
        let text = render_sentence(attr_idx, &name, &value);

        examples.push(Example {
            name,
            attribute,
            value,
            text,
        });

        if examples.len() >= take {
            break;
        }
    }

    examples
}

/// Split examples into `(train, probe)` with **zero overlapping `(name, attribute)` pairs**.
///
/// Algorithm:
/// 1. Collect all unique `(name, attribute)` pair keys from `examples`.
/// 2. Shuffle those keys with `seed`.
/// 3. First `(1 - probe_fraction)` fraction → train keys; rest → probe keys.
/// 4. Assign each `Example` to train or probe based on its key.
///
/// This guarantees the model never sees the `(name, attribute)` combination
/// in any train sentence that it will later be probed on.
pub fn split_train_probe(
    examples: Vec<Example>,
    probe_fraction: f32,
    seed: u64,
) -> (Vec<Example>, Vec<Example>) {
    let mut rng = StdRng::seed_from_u64(seed);

    // Collect and shuffle unique (name, attribute) keys.
    let mut keys: Vec<(String, String)> = examples
        .iter()
        .map(|e| (e.name.clone(), e.attribute.clone()))
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    keys.shuffle(&mut rng);

    let n_probe_keys = ((keys.len() as f32) * probe_fraction).round() as usize;
    // `keys` is already shuffled, so taking the first `n_probe_keys` gives a
    // random probe subset. (A prior version used `.rev().take()` which was
    // functionally identical but needlessly confusing.)
    let probe_keys: HashSet<(String, String)> = keys.into_iter().take(n_probe_keys).collect();

    let mut train = Vec::new();
    let mut probe = Vec::new();

    for ex in examples {
        if probe_keys.contains(&(ex.name.clone(), ex.attribute.clone())) {
            probe.push(ex);
        } else {
            train.push(ex);
        }
    }

    (train, probe)
}

/// Convert `Example`s into cloze-style probes.
///
/// For each example:
/// - `prompt`   = sentence stem up to (not including) the value, no trailing space
///   e.g. `"Alice's favorite color is"`
/// - `expected` = ` ` + value (leading space, no trailing period)
///   e.g. `" blue"`
///
/// The leading space in `expected` matches the ByteLevel tokenizer's encoding
/// of word-initial subwords, making token-level accuracy comparison exact.
pub fn to_cloze_probes(examples: &[Example]) -> Vec<ClozeProbe> {
    examples
        .iter()
        .map(|ex| {
            // Find the attribute index to get the right prompt template.
            let attr_idx = ATTRIBUTE_KEYS
                .iter()
                .position(|&k| k == ex.attribute.as_str())
                .expect("attribute key must be in ATTRIBUTE_KEYS");

            let prompt = render_prompt(attr_idx, &ex.name);
            let expected = format!(" {}", ex.value);

            ClozeProbe {
                name: ex.name.clone(),
                attribute: ex.attribute.clone(),
                prompt,
                expected,
            }
        })
        .collect()
}

/// Write a slice of serde-serializable items to a `.jsonl` file (one item per line).
///
/// Creates parent directories as needed. Overwrites any existing file.
pub fn write_jsonl<T: Serialize>(items: &[T], path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let file = std::fs::File::create(path)?;
    let mut writer = std::io::BufWriter::new(file);
    for item in items {
        let line = serde_json::to_string(item)?;
        writer.write_all(line.as_bytes())?;
        writer.write_all(b"\n")?;
    }
    Ok(())
}

/// Read a `.jsonl` file back into a `Vec<T>`.
pub fn read_jsonl<T: DeserializeOwned>(path: &Path) -> Result<Vec<T>> {
    let file = std::fs::File::open(path).map_err(PocError::Io)?;
    let reader = BufReader::new(file);
    let mut items = Vec::new();
    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let item: T = serde_json::from_str(trimmed)?;
        items.push(item);
    }
    Ok(items)
}

// ---------------------------------------------------------------------------
// NamesFactsCorpus — convenience builder
// ---------------------------------------------------------------------------

/// Owns the three generated datasets and provides a one-call `.save()`.
///
/// ```rust,no_run
/// # use continual_learning_poc::dataset::NamesFactsCorpus;
/// let corpus = NamesFactsCorpus::generate(800, 0.2, 100, 42);
/// corpus.save().unwrap();
/// // Produces:
/// //   data/stage1_names_facts.jsonl
/// //   data/stage1_probes.jsonl
/// //   data/stage1_forgetting_probes.jsonl
/// ```
pub struct NamesFactsCorpus {
    /// Training examples (the model is trained on these).
    pub train: Vec<Example>,
    /// Held-out probe examples (never trained on; measures Stage 1 generalization).
    pub probe: Vec<Example>,
    /// Cloze probes derived from a fixed subset of training examples.
    /// These are re-evaluated after Stage 2 — the accuracy delta is the forgetting number.
    pub forgetting_probe: Vec<ClozeProbe>,
}

impl NamesFactsCorpus {
    /// Generate all three datasets in one call.
    ///
    /// # Arguments
    /// - `n_examples`         — total examples before splitting (clamped to max unique pairs)
    /// - `probe_fraction`     — fraction of `(name, attribute)` keys held out for probing (e.g. `0.2`)
    /// - `forgetting_probe_n` — how many training examples to convert to forgetting probes
    /// - `seed`               — RNG seed; same seed → identical output
    pub fn generate(
        n_examples: usize,
        probe_fraction: f32,
        forgetting_probe_n: usize,
        seed: u64,
    ) -> Self {
        let all_examples = generate_corpus(n_examples, seed);
        let (train, probe) = split_train_probe(all_examples, probe_fraction, seed);

        // Take the first `forgetting_probe_n` train examples (deterministic order).
        let fp_n = forgetting_probe_n.min(train.len());
        let forgetting_probe = to_cloze_probes(&train[..fp_n]);

        NamesFactsCorpus {
            train,
            probe,
            forgetting_probe,
        }
    }

    /// Save all three datasets to the standard `data/` paths.
    ///
    /// | Path | Type |
    /// |------|------|
    /// | `data/stage1_names_facts.jsonl`       | `Vec<Example>` (train) |
    /// | `data/stage1_probes.jsonl`            | `Vec<Example>` (held-out probe) |
    /// | `data/stage1_forgetting_probes.jsonl` | `Vec<ClozeProbe>` |
    pub fn save(&self) -> Result<()> {
        write_jsonl(&self.train, Path::new("data/stage1_names_facts.jsonl"))?;
        write_jsonl(&self.probe, Path::new("data/stage1_probes.jsonl"))?;
        write_jsonl(
            &self.forgetting_probe,
            Path::new("data/stage1_forgetting_probes.jsonl"),
        )?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn test_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("clpoc_dataset_{}", name));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// ROADMAP §Phase 2 test 1:
    /// `generate_corpus(n, seed)` is deterministic for a fixed seed.
    #[test]
    fn test_generate_corpus_deterministic() {
        let a = generate_corpus(400, 42);
        let b = generate_corpus(400, 42);
        assert_eq!(
            a, b,
            "generate_corpus must be deterministic for the same seed"
        );
        assert_eq!(a.len(), 400);

        // Different seed → different order (with overwhelming probability).
        let c = generate_corpus(400, 99);
        assert_ne!(a, c, "different seeds should produce different orderings");
    }

    /// ROADMAP §Phase 2 test 2:
    /// train/probe split has no overlapping `(name, attribute)` pairs.
    #[test]
    fn test_split_no_overlap() {
        let examples = generate_corpus(400, 7);
        let (train, probe) = split_train_probe(examples, 0.2, 7);

        assert!(!train.is_empty(), "train set must not be empty");
        assert!(!probe.is_empty(), "probe set must not be empty");

        // Build a set of (name, attribute) keys from the train set.
        let train_keys: HashSet<(String, String)> = train
            .iter()
            .map(|e| (e.name.clone(), e.attribute.clone()))
            .collect();

        // Assert no probe example shares a (name, attribute) pair with any train example.
        for ex in &probe {
            assert!(
                !train_keys.contains(&(ex.name.clone(), ex.attribute.clone())),
                "overlap found: ({}, {}) appears in both train and probe",
                ex.name,
                ex.attribute
            );
        }
    }

    /// ROADMAP §Phase 2 test 3:
    /// Cloze probes strip exactly the expected value; prompt reconstructs cleanly.
    #[test]
    fn test_cloze_probe_format() {
        let examples = generate_corpus(50, 1);
        let probes = to_cloze_probes(&examples);

        assert_eq!(examples.len(), probes.len());

        for (ex, probe) in examples.iter().zip(probes.iter()) {
            // prompt must not end with '.'
            assert!(
                !probe.prompt.ends_with('.'),
                "prompt should not end with '.': {:?}",
                probe.prompt
            );
            // expected must start with a space
            assert!(
                probe.expected.starts_with(' '),
                "expected should start with ' ': {:?}",
                probe.expected
            );
            // expected must not contain '.'
            assert!(
                !probe.expected.contains('.'),
                "expected should not contain '.': {:?}",
                probe.expected
            );
            // expected value (trimmed) must match example value
            assert_eq!(
                probe.expected.trim(),
                ex.value.as_str(),
                "expected value mismatch for example {:?}",
                ex
            );
            // prompt + expected + "." must reconstruct the original sentence
            let reconstructed = format!("{}{}.", probe.prompt, probe.expected);
            assert_eq!(
                reconstructed, ex.text,
                "reconstruction failed:\n  got:      {:?}\n  expected: {:?}",
                reconstructed, ex.text
            );
        }
    }

    /// Bonus: write_jsonl → read_jsonl round-trip.
    #[test]
    fn test_write_read_jsonl_roundtrip() -> crate::error::Result<()> {
        let dir = test_dir("jsonl_roundtrip");
        let path = dir.join("examples.jsonl");

        let examples = generate_corpus(100, 55);
        write_jsonl(&examples, &path)?;

        let loaded: Vec<Example> = read_jsonl(&path)?;
        assert_eq!(
            examples, loaded,
            "jsonl round-trip must preserve all fields"
        );

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    /// NamesFactsCorpus::generate produces all three sets with correct sizes.
    #[test]
    fn test_names_facts_corpus_generate() {
        let corpus = NamesFactsCorpus::generate(400, 0.2, 50, 42);

        // Train + probe together = all examples (no data lost).
        let total = corpus.train.len() + corpus.probe.len();
        assert!(total > 0 && total <= 400);

        // Forgetting probes ≤ min(forgetting_probe_n, train.len())
        assert!(corpus.forgetting_probe.len() <= 50);
        assert!(corpus.forgetting_probe.len() <= corpus.train.len());

        // Every forgetting probe name+attr must exist in train.
        let train_keys: HashSet<(String, String)> = corpus
            .train
            .iter()
            .map(|e| (e.name.clone(), e.attribute.clone()))
            .collect();
        for fp in &corpus.forgetting_probe {
            assert!(
                train_keys.contains(&(fp.name.clone(), fp.attribute.clone())),
                "forgetting probe ({}, {}) not found in train set",
                fp.name,
                fp.attribute
            );
        }
    }
}
