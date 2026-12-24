-- TinyNav map v1. Shared by the C++ writer and the offline importer.
PRAGMA application_id = 0x544e4156;
PRAGMA user_version = 1;

CREATE TABLE arrays (
    scope    TEXT NOT NULL CHECK (scope IN ('map', 'frame', 'odom')),
    stamp_ns INTEGER NOT NULL CHECK (typeof(stamp_ns) = 'integer' AND (scope != 'map' OR stamp_ns = 0)),
    name     TEXT NOT NULL CHECK (length(name) BETWEEN 1 AND 255),
    dtype    TEXT NOT NULL CHECK (dtype IN (
        '|b1', '|i1', '|u1', '<i2', '<u2', '<i4', '<u4', '<i8', '<u8', '<f2', '<f4', '<f8'
    )),
    shape    TEXT NOT NULL CHECK (typeof(shape) = 'text'),
    data     BLOB NOT NULL CHECK (typeof(data) = 'blob'),
    PRIMARY KEY (scope, stamp_ns, name)
);
CREATE INDEX field_stamps ON arrays (scope, name, stamp_ns);
