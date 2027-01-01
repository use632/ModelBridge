//! Enforces Conversation ownership during concurrent writes.
use base64::{engine::general_purpose::STANDARD, Engine};
use sha2::{Digest, Sha256};
use sqlx::{Row, Sqlite, Transaction};

use crate::{Error, Result};

use super::{compression, now_ms, Store};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BlobId([u8; 32]);

impl BlobId {
    pub fn digest(data: &[u8]) -> Self {
        Self(Sha256::digest(data).into())
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let value: [u8; 32] = bytes.try_into().map_err(|_| {
            Error::Protocol(format!("BlobID must be 32 bytes, got {}", bytes.len()))
        })?;
        Ok(Self(value))
    }

    pub fn from_base64(value: &str) -> Result<Self> {
        let decoded = STANDARD
            .decode(value)
            .map_err(|error| Error::Protocol(format!("invalid BlobID base64: {error}")))?;
        Self::from_bytes(&decoded)
    }

    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
    pub fn to_base64(&self) -> String {
        STANDARD.encode(self.0)
    }
}

#[derive(Clone, Debug)]
pub struct BlobEdge {
    pub child: BlobId,
    pub field_name: String,
}

impl Store {
    pub async fn put_blob(&self, data: &[u8], edges: &[BlobEdge]) -> Result<BlobId> {
        let _write = self.writes.lock().await;
        let blob_id = BlobId::digest(data);
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        Self::put_blob_tx(&mut tx, &blob_id, data, edges).await?;
        tx.commit().await?;
        Ok(blob_id)
    }

    pub(crate) async fn put_blob_tx(
        tx: &mut Transaction<'_, Sqlite>,
        blob_id: &BlobId,
        data: &[u8],
        edges: &[BlobEdge],
    ) -> Result<()> {
        let encoded = compression::encode(data)?;
        sqlx::query("INSERT OR IGNORE INTO blobs(blob_id, data, encoding, created_at_ms) VALUES (?, ?, ?, ?)")
            .bind(blob_id.as_bytes().as_slice())
            .bind(&encoded.data)
            .bind(encoded.encoding)
            .bind(now_ms())
            .execute(&mut **tx)
            .await?;
        for edge in edges {
            let child_exists = sqlx::query("SELECT 1 FROM blobs WHERE blob_id = ?")
                .bind(edge.child.as_bytes().as_slice())
                .fetch_optional(&mut **tx)
                .await?
                .is_some();
            if !child_exists {
                tracing::debug!(
                    child_blob_id = %edge.child.to_base64(),
                    field_name = %edge.field_name,
                    "Skipping Blob edge to missing child"
                );
                continue;
            }
            sqlx::query(
                "INSERT OR IGNORE INTO blob_edges(parent_blob_id, child_blob_id, field_name) VALUES (?, ?, ?)",
            )
            .bind(blob_id.as_bytes().as_slice())
            .bind(edge.child.as_bytes().as_slice())
            .bind(&edge.field_name)
            .execute(&mut **tx)
            .await?;
        }
        Ok(())
    }

    pub async fn get_blob(&self, blob_id: &BlobId) -> Result<Option<Vec<u8>>> {
        let row = sqlx::query("SELECT data, encoding FROM blobs WHERE blob_id = ?")
            .bind(blob_id.as_bytes().as_slice())
            .fetch_optional(&self.pool)
            .await?;
        row.map(|row| {
            let data: Vec<u8> = row.get("data");
            let encoding: String = row.get("encoding");
            compression::decode(&data, &encoding)
        })
        .transpose()
    }

    pub async fn blob_closure(&self, roots: &[BlobId]) -> Result<Vec<BlobId>> {
        let mut seen = std::collections::HashSet::new();
        let mut stack = roots.to_vec();
        while let Some(id) = stack.pop() {
            if !seen.insert(id.clone()) {
                continue;
            }
            let rows = sqlx::query("SELECT child_blob_id FROM blob_edges WHERE parent_blob_id = ?")
                .bind(id.as_bytes().as_slice())
                .fetch_all(&self.pool)
                .await?;
            for row in rows {
                stack.push(BlobId::from_bytes(row.get::<Vec<u8>, _>(0).as_slice())?);
            }
        }
        let mut closure: Vec<_> = seen.into_iter().collect();
        closure.sort_by(|left, right| left.as_bytes().cmp(right.as_bytes()));
        Ok(closure)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn temp_store() -> (tempfile::TempDir, Store) {
        let directory = tempfile::tempdir().unwrap();
        let url = format!("sqlite://{}", directory.path().join("test.db").display());
        let store = Store::connect(&url).await.unwrap();
        (directory, store)
    }

    #[tokio::test]
    async fn edges_to_missing_children_are_skipped() {
        let (_directory, store) = temp_store().await;
        let missing = BlobId::digest(b"missing child");
        let parent = store
            .put_blob(
                b"parent with missing child",
                &[BlobEdge {
                    child: missing,
                    field_name: "missing".into(),
                }],
            )
            .await
            .unwrap();
        assert!(store.get_blob(&parent).await.unwrap().is_some());
        assert_eq!(store.blob_closure(&[parent]).await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn edges_to_present_children_are_recorded() {
        let (_directory, store) = temp_store().await;
        let child = store.put_blob(b"child", &[]).await.unwrap();
        let parent = store
            .put_blob(
                b"parent",
                &[BlobEdge {
                    child: child.clone(),
                    field_name: "child".into(),
                }],
            )
            .await
            .unwrap();
        let closure = store.blob_closure(&[parent]).await.unwrap();
        assert_eq!(closure.len(), 2);
        assert!(closure.contains(&child));
    }
}
