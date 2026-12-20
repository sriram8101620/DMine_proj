use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

use dfs_cnot_env::N_PAIRS;

use crate::{letters, NAMES};

struct Base { stage2_rank: usize, row: usize, f: f64, from_deep: bool, pairs: Vec<usize> }

fn read_csv(path: &str) -> (Vec<String>, Vec<Vec<String>>) {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let header = lines.next().unwrap_or_else(|| panic!("{path} is empty")).split(',').map(str::to_string).collect();
    (header, lines.map(|l| l.split(',').map(str::to_string).collect()).collect())
}

fn col(header: &[String], name: &str, path: &str) -> usize {
    header.iter().position(|h| h == name).unwrap_or_else(|| panic!("{path}: no column {name}"))
}

fn parse_pairs(s: &str) -> Vec<usize> {
    s.split_whitespace()
        .map(|w| NAMES.iter().position(|&n| n == w).unwrap_or_else(|| panic!("unknown pair {w}")))
        .collect()
}

fn read_bases(dir: &str, top: usize) -> Vec<Base> {
    let p2 = format!("{dir}/stage2.csv");
    let (h, rows) = read_csv(&p2);
    let (c_rank, c_row, c_f, c_pairs) = (col(&h, "rank", &p2), col(&h, "row", &p2), col(&h, "best_f", &p2), col(&h, "pairs", &p2));
    let mut bases: Vec<Base> = rows.iter().map(|r| Base {
        stage2_rank: r[c_rank].parse().unwrap(),
        row: r[c_row].parse().unwrap(),
        f: r[c_f].parse().unwrap(),
        from_deep: false,
        pairs: parse_pairs(&r[c_pairs]),
    }).collect();
    let pd = format!("{dir}/deep/deep.csv");
    if std::path::Path::new(&pd).exists() {
        let (h, rows) = read_csv(&pd);
        let (c_row, c_f) = (col(&h, "row", &pd), col(&h, "refined_f", &pd));
        for r in &rows {
            let row: usize = r[c_row].parse().unwrap();
            let f: f64 = r[c_f].parse().unwrap();
            let b = bases.iter_mut().find(|b| b.row == row).unwrap_or_else(|| panic!("{pd}: row {row} not in stage 2"));
            if f > b.f { b.f = f; b.from_deep = true; }
        }
    }
    bases.sort_by(|a, b| b.f.total_cmp(&a.f).then(a.stage2_rank.cmp(&b.stage2_rank)));
    let n = top.min(bases.len());
    let cut = bases[n - 1].f;
    let keep = n + bases[n..].iter().take_while(|b| cut - b.f < 1e-9).count();
    bases.truncate(keep);
    let len = bases[0].pairs.len();
    assert!(bases.iter().all(|b| b.pairs.len() == len), "{dir}: bases of different lengths");
    assert!(bases.iter().all(|b| b.pairs.windows(2).all(|w| w[0] != w[1])), "{dir}: base with repeated neighbours");
    bases
}

struct Out { pairs: Vec<usize>, rows: Vec<usize>, sources: Vec<String> }

struct Counts { raw: usize, dropped: usize, per_base: Vec<usize> }

fn insertions(bases: &[Base], k: usize) -> (Vec<Out>, Counts) {
    let mut index: HashMap<Vec<usize>, usize> = HashMap::new();
    let mut outs: Vec<Out> = Vec::new();
    let mut counts = Counts { raw: 0, dropped: 0, per_base: Vec::new() };
    for b in bases {
        let m = b.pairs.len() + k;
        let slots: Vec<Vec<usize>> = match k {
            1 => (0..m).map(|i| vec![i]).collect(),
            2 => (0..m).flat_map(|i| (i + 1..m).map(move |j| vec![i, j])).collect(),
            _ => panic!("k must be 1 or 2"),
        };
        let mut mine: HashSet<usize> = HashSet::new();
        for pos in &slots {
            for code in 0..N_PAIRS.pow(k as u32) {
                let ins: Vec<usize> = (0..k).map(|t| code / N_PAIRS.pow((k - 1 - t) as u32) % N_PAIRS).collect();
                let mut rest = b.pairs.iter();
                let u: Vec<usize> = (0..m)
                    .map(|p| match pos.iter().position(|&q| q == p) { Some(t) => ins[t], None => *rest.next().unwrap() })
                    .collect();
                counts.raw += 1;
                if u.windows(2).any(|w| w[0] == w[1]) { counts.dropped += 1; continue; }
                let mut src = b.row.to_string();
                for t in 0..k { write!(src, ":{}:{}", pos[t] + 1, NAMES[ins[t]]).unwrap(); }
                let id = *index.entry(u.clone()).or_insert_with(|| {
                    outs.push(Out { pairs: u, rows: Vec::new(), sources: Vec::new() });
                    outs.len() - 1
                });
                let o = &mut outs[id];
                if o.rows.last() != Some(&b.row) { o.rows.push(b.row); }
                o.sources.push(src);
                mine.insert(id);
            }
        }
        counts.per_base.push(mine.len());
    }
    (outs, counts)
}

pub fn run(outdir: &str, args: &[String]) {
    let mut top = 25;
    let mut dirs: Vec<&str> = Vec::new();
    for a in args {
        match a.split_once('=') {
            Some(("top", v)) => top = v.parse().unwrap(),
            Some((k, _)) => panic!("unknown parameter {k}"),
            None => dirs.push(a),
        }
    }
    std::fs::create_dir_all(outdir).unwrap();
    let mut summary = String::new();
    let mut bases_csv = String::from("length,rank,row,stage2_rank,best_f,f_from,pairs\n");
    writeln!(summary, "bases: top {top} per length by best known F (stage 2 or deep refinement), ties with the last included").unwrap();
    writeln!(summary, "dropped: new sequences with two identical neighbouring pulses\n").unwrap();
    for dir in dirs {
        let bases = read_bases(dir, top);
        let n = bases[0].pairs.len();
        for (i, b) in bases.iter().enumerate() {
            writeln!(bases_csv, "{n},{},{},{},{:.15},{},{}", i + 1, b.row, b.stage2_rank, b.f,
                if b.from_deep { "deep" } else { "stage2" }, letters(&b.pairs)).unwrap();
        }
        writeln!(summary, "L{n} ({dir}): {} bases, F {:.6} .. {:.6}", bases.len(), bases[0].f, bases[bases.len() - 1].f).unwrap();
        for k in 1..=2 {
            let (outs, c) = insertions(&bases, k);
            let mut csv = String::from("row,pairs,n_bases,sources\n");
            for (i, o) in outs.iter().enumerate() {
                writeln!(csv, "{i},{},{},{}", letters(&o.pairs), o.rows.len(), o.sources.join(";")).unwrap();
            }
            let file = format!("{outdir}/L{n}_plus{k}.csv");
            std::fs::write(&file, csv).unwrap();
            let shared = outs.iter().filter(|o| o.rows.len() > 1).count();
            let (lo, hi) = (c.per_base.iter().min().unwrap(), c.per_base.iter().max().unwrap());
            writeln!(summary, "  +{k} pulse{}: {} insertions, {} dropped, {} distinct sequences of length {} ({} to {} per base, {} from more than one base) -> {file}",
                if k == 1 { "" } else { "s" }, c.raw, c.dropped, outs.len(), n + k, lo, hi, shared).unwrap();
        }
    }
    std::fs::write(format!("{outdir}/bases.csv"), bases_csv).unwrap();
    std::fs::write(format!("{outdir}/summary.txt"), &summary).unwrap();
    print!("{summary}");
}
